from __future__ import annotations

import glob
import json
import os
import random

from typing import Any, Generator, Iterable, Iterator, NamedTuple
from pathlib import Path
from contextlib import contextmanager

from tmt.util import validation, files, configs
from tmt.util.base import types, texts

from tmt.model import model, tokenizers

# seed

@contextmanager
def preserve_seed() -> Generator[None, None, None]:
    import mlx.core as mx

    pystate = random.getstate()
    mxstate = mx.random.state[0]

    try: yield
    finally:
        random.setstate(pystate)
        mx.random.state[0][...] = mxstate

def seed(s: int) -> None:
    import mlx.core as mx

    validation.Number(s, 'Seed').valid_seed()
    random.seed(s)
    mx.random.seed(s)

# config handling

def validate_config(config: configs.Config) -> configs.Config:
    validation.Value(config, 'model config').instance(configs.Config)
    model.validate(config)

    return config

def validate_headers(path: types.FilePath) -> tuple[configs.Config, tokenizers.Merges | None]:
    with validation.trycatch((UnicodeDecodeError, json.JSONDecodeError), texts.CHECKPOINT_HEADER(), True):
        # decode envelope

        with open(path, 'rb') as source:
            size = os.fstat(source.fileno()).st_size

            length = source.read(8)
            validation.Number(len(length), 'Checkpoint header length (truncated!)').equals(8)

            length = int.from_bytes(length, 'little')
            validation.Number(length, 'Checkpoint header length').positive().at_most(size - 8)

            raw = source.read(length)
            validation.Number(len(raw), 'Checkpoint header (truncated!)').equals(length)

        envelope = json.loads(raw.decode('utf-8'))

    # validate header

    validation.Mapping(envelope, 'Checkpoint header').nonempty()

    meta = envelope.get('__metadata__')
    validation.Mapping(meta, 'Checkpoint metadata')
    validation.String(meta.get('tmt'), 'Checkpoint metadata')

    validation.require(envelope.keys() - {'__metadata__'}, texts.CHECKPOINT_NO_TENSORS)

    # validate config

    with validation.trycatch(ValueError, texts.CHECKPOINT_JSON()):
        raw_config: dict[str, Any] = json.loads(meta.get('tmt'))

    validation.Mapping(raw_config, 'Checkpoint config')
    validation.Mapping(raw_config.get('model'), 'Checkpoint model config')

    validation.String(raw_config.get('version'), 'Checkpoint version').equals(configs.VERSION)

    validation.Mapping(raw_config.get('tokenizer'), 'Tokenizer metadata')
    validation.Value(raw_config['tokenizer'].get('merges'), 'Tokenizer merges').instance(list | None)

    with validation.from_file(path): config = configs.Config.parse(raw_config['model'])
    validation.Number(config.core.vocab, 'core.vocab (Checkpoint model config)')

    return config, raw_config['tokenizer'].get('merges')

def dump_headers(config: configs.Config, merges: tokenizers.Merges | None):
    return json.dumps({'version': configs.VERSION, 'model': config.dump(), 'tokenizer': {'merges': merges}})

def load_config(path: types.FilePath, overrides: Iterable[str] = ()) -> configs.Config:
    validation.Path(path).not_checkpoint('a model config JSON such as model.json')

    config = configs.Config.parse(files.read_json(path))
    if overrides: config = configs.override(config, configs.parse_overrides(config, overrides))

    return validate_config(config)

# tree handling

def flatten(tree: Any, key: str) -> dict[str, Any]:
    import mlx.utils as util
    return {f'{key}.{name}': value for name, value in util.tree_flatten(tree)}

def unflatten(tensors: dict[str, Any], key: str) -> Any:
    import mlx.utils as util

    return util.tree_unflatten([
        (name[len(key) + 1:], value)
        for name, value in tensors.items()
        if name.startswith(f'{key}.')
    ])

# save load

def save(path: types.FilePath, m: model.Model, config: configs.Config, merges: tokenizers.Merges | None):
    import mlx.core as mx

    validate_config(config)
    validation.require(config == m.config, texts.CHECKPOINT_CONFIG)
    meta = dump_headers(config, merges)

    m.optimizer.opt.init(m.trainable_parameters())
    parameters = flatten(m.parameters(), 'm')
    parameters.update(flatten(m.optimizer.opt.state, 'o'))
    m.optimizer.evaluate(m)

    path = Path(path)
    validation.Path(path).parent()

    with files.atomic_output(path, mode = 0o600, suffix = '.safetensors') as temp:
        mx.save_safetensors(temp, parameters, metadata = {'tmt': meta})

class Loaded(NamedTuple):
    model: model.Model
    config: configs.Config

def load(path: types.FilePath) -> Loaded:
    import mlx.core as mx

    config, merges = validate_headers(path)
    validate_config(config)

    with preserve_seed():
        seed(0)
        m = model.Model(config, merges)
        m.optimizer.opt.init(m.trainable_parameters())

        expected = flatten(m.parameters(), 'm')
        expected.update(flatten(m.optimizer.opt.state, 'o'))

        with validation.trycatch(Exception, texts.CHECKPOINT_INVALID(), True):
            tensors = mx.load(path)

        dynamic = {
            f'm.blocks.{index}.{name}'
            for index, block in enumerate(m.blocks)
            for name in block.dynamicfields
        }

        validation.Mapping(tensors, 'checkpoint tensors').keys(expected)
        for key, value in expected.items():
            if key in dynamic:
                validation.Array(tensors[key], f'checkpoint tensors: {key}').shape((None, *value.shape[1:])).dtype(value.dtype)
            else:
                validation.Array(tensors[key], f'checkpoint tensors: {key}').like(value)

        runtime = [
            {name: tensors[f'm.blocks.{index}.{name}'] for name in block.fields()}
            for index, block in enumerate(m.blocks)
        ]

        m.update(unflatten(tensors, 'm'))
        m.restore(runtime)
        m.optimizer.opt.state = unflatten(tensors, 'o')
        m.optimizer.compiled = None

        m.optimizer.evaluate(m)
        return Loaded(m, m.config)

# byte data handling

class ByteFiles:
    def __init__(self, pattern: types.FilePath) -> None:
        self.paths = sorted(glob.glob(pattern, recursive = True))
        validation.require(self.paths, lambda: texts.VAL_GLOB_NONE('Globs', str(pattern)))

        for path in self.paths:
            if Path(path).is_dir(): continue
            with open(path, 'rb') as file: file.read(1)

        self.pattern = str(pattern)

    def get(self, size: int = -1) -> Iterator[bytes]:
        validation.Number(size, 'Byte budget').integer()
        remaining = size

        for path in self.paths:
            if Path(path).is_dir(): continue

            if remaining == 0: break

            data = Path(path).read_bytes()
            if not data: continue

            if remaining > 0:
                data = data[:remaining]
                remaining -= len(data)

            yield data

    def validate(self, size: int = -1, role: str | None = None) -> ByteFiles:
        # a document of n bytes holds n - 1 byte pairs, so a 1-byte budget has none
        targets = sum(max(len(document) - 1, 0) for document in self.get(size))

        where = '' if role is None else f' ({role} glob {self.pattern!r}, byte budget {size})'
        validation.Number(targets, f'Byte documents{where}').positive()
        
        return self

    def shuffle(self, seed: int) -> ByteFiles:
        import random
        random.Random(seed).shuffle(self.paths)

        return self

    def filenames(self) -> list[str]:
        return [str(Path(path).resolve()) for path in self.paths if not Path(path).is_dir()]

    @staticmethod
    def load(pattern: types.FilePath, size: int = -1) -> Iterator[bytes]:
        yield from ByteFiles(pattern).get(size)

class DummyByteFiles:
    def __init__(self, pattern: types.FilePath) -> None:
        self.pattern = pattern
        
    def filenames(self) -> list[str]: return []

def data_record(data: ByteFiles | DummyByteFiles, max_bytes: int | None = None) -> dict[str, Any]:
    '''What a run or a sweep records of a data set. A budget of -1 is recorded, None is not.'''
    record = {'glob': data.pattern, 'files': data.filenames()}
    if max_bytes is not None: record['max_bytes'] = max_bytes

    return record
