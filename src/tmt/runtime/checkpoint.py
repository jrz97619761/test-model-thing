from __future__ import annotations

import glob
import json
import os
import random

from typing import Any, Generator, Iterator, NamedTuple
from pathlib import Path
from contextlib import contextmanager

from tmt.util import validation, files, configs
from tmt.util.base import types, texts

from tmt.model import model, blocks, tokenizers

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

    validation.seed(s)
    random.seed(s)
    mx.random.seed(s)

# config handling

def validate_config(config: configs.Config) -> configs.Config:
    validation.instance(config, configs.Config, 'Model config')

    for key, value in config.items():
        # custom blocks and losses can have custom config params
        validation.expectall([
            lambda k = key: validation.none(configs.DEFAULT_CONFIG.get(k), 'Config key'),
            lambda k = key, v = value: validation.equality(type(v), type(configs.DEFAULT_CONFIG.get(k, None)), 'Config key')
        ], or_gate = True, msg = f'model config has type mismatch at key \'{key}\'')
        
    for key, registry in zip(('block', 'loss'), (blocks.BLOCKS, blocks.LOSSES)): validation.key_exists(config[key], registry, f'Config key \'{key}\'')
    for key in ('dim', 'layers', 'spread'): validation.positive(config[key], f'Config key \'{key}\'')
    validation.positive(config['temp'], 'Config key \'temp\'', strict = False)

    validation.bounded(len(config['lr']), 'eq', 3, 'Config key \'lr\'')
    for value in config['lr']: validation.positive(value, 'Config lr setting', strict = False)

    lower, upper, rate = config['lr']
    validation.bounded(upper, 'gt', lower, 'Learning rate bounds')

    for value, name in zip((config['temp'], rate), ('temp', 'lr rate')): validation.finite(value, name)

    return config

def validate_headers(path: types.FilePath) -> tuple[configs.Config, tokenizers.Merges | None]:
    with validation.trycatch((UnicodeDecodeError, json.JSONDecodeError), 'Failed to decode checkpoint header', True):
        # decode envelope

        with open(path, 'rb') as source:
            size = os.fstat(source.fileno()).st_size

            length = source.read(8)
            validation.bounded(len(length), 'eq', 8, 'Checkpoint header length (truncated!)')

            length = int.from_bytes(length, 'little')
            validation.expectall([
                lambda: validation.bounded(length, 'ne', 0, 'Checkpoint header length'),
                lambda: validation.bounded(length, 'le', size - 8, 'Checkpoint header length')
            ])

            raw = source.read(length)
            validation.bounded(len(raw), 'eq', length, 'Checkpoint header (truncated!)')

        envelope = json.loads(raw.decode('utf-8'))

    # validate header

    validation.instance(envelope, dict, 'Checkpoint header')
    validation.iterable_nonempty(envelope, 'Checkpoint header object')

    meta = envelope.get('__metadata__')
    validation.instance(meta, dict, 'Checkpoint metadata')
    validation.instance(meta.get('tmt'), str, 'Checkpoint metadata')

    validation.expectall([
        lambda k = key: validation.equality(k, '__metadata__', 'Checkpoint tensor data', invert = True)
        for key in envelope
    ], or_gate = True, msg = 'Checkpoint has no valid tensors')

    # validate config

    with validation.trycatch(ValueError, 'Checkpoint config is invalid JSON'):
        raw_config: dict[str, Any] = json.loads(meta.get('tmt'))

    validation.instance(raw_config, dict, 'Checkpoint config')
    validation.instance(raw_config.get('model'), dict, 'Checkpoint model config')

    validation.instance(raw_config.get('version'), int, 'Checkpoint version')
    validation.equality(raw_config.get('version'), configs.VERSION, 'Checkpoint version')

    validation.instance(raw_config.get('tokenizer'), dict, 'Tokenizer metadata')
    validation.instance(raw_config['tokenizer'].get('merges'), list | None, 'Tokenizer merges')

    return {
        key: types.tuplify(value)
        for key, value in raw_config['model'].items()
    }, raw_config['tokenizer'].get('merges')

def dump_headers(config: configs.Config, merges: tokenizers.Merges | None):
    return json.dumps({'version': configs.VERSION, 'model': config, 'tokenizer': {'merges': merges}})

def load_config(path: types.FilePath) -> configs.Config:
    data = files.read_json(path)
    validation.instance(data, dict, 'Config json')

    config = {**configs.DEFAULT_CONFIG, **configs.ungroup_config(data)}
    validate_config(config)

    return config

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
    meta = dump_headers(config, merges)

    m.optimizer.opt.init(m.trainable_parameters())
    parameters = flatten(m.parameters(), 'm')
    parameters.update(flatten(m.optimizer.opt.state, 'o'))
    m.optimizer.evaluate(m)

    path = Path(path)
    validation.path_parent(path)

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

        with validation.trycatch(Exception, 'invalid checkpoint', True):
            tensors = mx.load(path)

        dynamic = {
            f'm.blocks.{index}.{name}'
            for index, block in enumerate(m.blocks)
            for name in block.dynamicfields
        }

        validation.key_difference(tensors, expected, 'checkpoint tensors')
        for key, value in expected.items():
            if key in dynamic:
                validation.array_shape(tensors[key], (None, *value.shape[1:]), value.dtype, f'checkpoint tensors: {key}')
            else:
                validation.array_match(tensors[key], value, f'checkpoint tensors: {key}')

        runtime = [
            {name: tensors[f'm.blocks.{index}.{name}'] for name in block.fields()}
            for index, block in enumerate(m.blocks)
        ]

        m.update(unflatten(tensors, 'm'))
        m.restore(runtime)
        m.optimizer.opt.state = unflatten(tensors, 'o')
        m.optimizer.compiled = None

        m.optimizer.evaluate(m)
        return Loaded(m, config)

# byte data handling

class ByteFiles:
    def __init__(self, pattern: types.FilePath) -> None:
        self.paths = sorted(glob.glob(pattern, recursive = True))
        validation.expectall([
            lambda: validation.iterable_nonempty(self.paths, 'Globs')
        ], msg = texts.VAL_GLOB_NONE('Globs', str(pattern)))

        for path in self.paths:
            if Path(path).is_dir(): continue
            with open(path, 'rb') as file: file.read(1)

        self.pattern = str(pattern)

    def get(self, size: int = -1) -> Iterator[bytes]:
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
        validation.positive(targets, f'Byte documents{where}')
        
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
