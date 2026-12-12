from __future__ import annotations

import glob
import json
import os
import random
import stat
import tempfile

from typing import Any, Generator, Iterator, Literal, NamedTuple
from pathlib import Path
from contextlib import contextmanager

import tmt.util.validation as validation
import tmt.util.files as files
import tmt.util.configs as configs

import tmt.model.model as model
import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers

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
    validation.instance(config, configs.Config, 'model config')

    for key, value in config.items():
        validation.require(
            (configs.DEFAULT_CONFIG.get(key) is None) or type(value) == type(configs.DEFAULT_CONFIG[key]),
            f'model config has type mismatch at key \'{key}\''
        ) # custom blocks and losses can have custom config params

    for key, registry in zip(('block', 'loss'), (blocks.BLOCKS, blocks.LOSSES)): validation.key_exists(config[key], registry)
    for key in ('dim', 'layers', 'spread'): validation.positive(config[key], f'config key \'{key}\'')
    validation.positive(config['temp'], 'config key \'temp\'', strict = False)

    validation.require(len(config['lr']) == 3, 'config key \'lr\' should hold lower, upper and rate')
    for value in config['lr']: validation.positive(value, 'config learning rate key', strict = False)

    lower, upper, rate = config['lr']
    validation.require(upper > lower, 'invalid learning rate bounds')

    for value, name in zip((config['temp'], rate), ('temp', 'lr rate')): validation.finite(value, name)

    return config

def validate_headers(path: validation.FilePath) -> tuple[configs.Config, tokenizers.Merges | None]:
    with validation.trycatch((UnicodeDecodeError, json.JSONDecodeError), 'failed to decode checkpoint header', True):
        # decode envelope

        with open(path, 'rb') as source:
            size = os.fstat(source.fileno()).st_size

            length = source.read(8)
            validation.require(len(length) == 8, 'truncated checkpoint header length')

            length = int.from_bytes(length, 'little')
            validation.require(length != 0 and length <= size - 8, 'invalid checkpoint header length')

            raw = source.read(length)
            validation.require(len(raw) == length, 'truncated checkpoint header')

        envelope = json.loads(raw.decode('utf-8'))

    # validate header

    validation.instance(envelope, dict, 'checkpoint header')
    validation.require(bool(envelope), 'checkpoint header object must be nonempty')

    meta = envelope.get('__metadata__')
    validation.instance(meta, dict, 'checkpoint metadata')
    validation.instance(meta.get('tmt'), str, 'checkpoint metadata')

    validation.require(any(key != '__metadata__' for key in envelope), 'checkpoint has no tensors')

    # validate config

    with validation.trycatch(ValueError, 'checkpoint config is invalid json'):
        raw_config: dict[str, Any] = json.loads(meta.get('tmt'))

    validation.instance(raw_config, dict, 'checkpoint config')
    validation.instance(raw_config.get('model'), dict, 'checkpoint model config')

    validation.instance(raw_config.get('version'), int, 'checkpoint version')
    validation.require(raw_config.get('version') == configs.VERSION, 'checkpoint version is not 2')

    validation.instance(raw_config.get('tokenizer'), dict, 'tokenizer metadata')
    validation.instance(raw_config['tokenizer'].get('merges'), list | None, 'tokenizer merges')

    return {
        key: validation.tuplify(value)
        for key, value in raw_config['model'].items()
    }, raw_config['tokenizer'].get('merges')

def dump_headers(config: configs.Config, merges: tokenizers.Merges | None):
    return json.dumps({'version': configs.VERSION, 'model': config, 'tokenizer': {'merges': merges}})

def load_config(path: validation.FilePath) -> configs.Config:
    data = files.read_json(path)
    validation.instance(data, dict, 'config json')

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

def save(path: validation.FilePath, m: model.Model, config: configs.Config, merges: tokenizers.Merges | None):
    import mlx.core as mx

    validate_config(config)
    meta = dump_headers(config, merges)

    m.optimizer.opt.init(m.trainable_parameters())
    parameters = flatten(m.parameters(), 'm')
    parameters.update(flatten(m.optimizer.opt.state, 'o'))
    m.optimizer.evaluate(m)

    path = Path(path)
    validation.file_parent(path)

    with tempfile.NamedTemporaryFile(
        dir = path.parent, prefix = f'.{path.name}.', suffix = '.safetensors', delete = False
    ) as file: temp = Path(file.name)

    try:
        mx.save_safetensors(temp, parameters, metadata = {'tmt': meta})
        with temp.open('rb') as file:
            try: mode = stat.S_IMODE(path.stat().st_mode)
            except FileNotFoundError: pass
            else: temp.chmod(mode)

            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok = True)

class Loaded(NamedTuple):
    model: model.Model
    config: configs.Config

def load(path: validation.FilePath) -> Loaded:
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
    def __init__(self, pattern: validation.FilePath) -> None:
        self.paths = sorted(glob.glob(pattern, recursive = True))
        validation.require(self.paths, f'no files matched glob {pattern!r}')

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
        validation.require(targets, f'byte documents require at least 1 byte pair{where}')

        return self

    def shuffle(self, seed: int) -> ByteFiles:
        import random
        random.Random(seed).shuffle(self.paths)

        return self

    def filenames(self) -> list[str]:
        return [str(Path(path).resolve()) for path in self.paths if not Path(path).is_dir()]

    @staticmethod
    def load(pattern: validation.FilePath, size: int = -1) -> Iterator[bytes]:
        yield from ByteFiles(pattern).get(size)

class DummyByteFiles:
    def __init__(self, pattern: validation.FilePath) -> None:
        self.pattern = pattern
        
    def filenames(self) -> list[str]: return []
