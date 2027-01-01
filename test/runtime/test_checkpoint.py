from __future__ import annotations
import pytest

from pathlib import Path
from types import NoneType
from typing import Any, TYPE_CHECKING
from collections.abc import Callable
import json

import mlx.core as mx

import helpers.util as helpers

from tmt.runtime.checkpoint import load_config, validate_config
from tmt.model.blocks import BLOCKS
from tmt.model.losses import LOSSES
from tmt.util.configs import CUSTOM, VERSION, Opt, TMT0Config
from tmt.util.base import texts
from tmt.util.base.errors import TMTError

if TYPE_CHECKING:
    from tmt.model.model import Model

type SavedCheckpoint = tuple[Path, Model, dict[str, mx.array], dict[str, str]]

def write_config(workspace: helpers.MockWorkspace, data: Any) -> Path:
    workspace.write(workspace.config, data if isinstance(data, str) else json.dumps(data))
    return workspace.get(workspace.config)

def test_config_save_load(mock_workspace: helpers.MockWorkspace):
    config = helpers.MockConfig().config
    path = write_config(mock_workspace, validate_config(config).dump())
    assert load_config(path) == config

@pytest.mark.parametrize(('contents', 'message'), [
    ('{', texts.FILES_INVALID_JSON('')),
    ('[]', texts.VAL_INSTANCE('config', list, dict)),
    ('{"core": {}}', texts.VAL_DICT_DIFF_MISSING('config', ['hparams', 'modules'], ['core', 'hparams', 'modules'])),
    ({'core': {}}, texts.VAL_DICT_DIFF_MISSING('config.core', ['dim', 'layers'], ['dim', 'layers'])),
    ({'hparams': {'opt': {}}}, texts.VAL_DICT_DIFF_MISSING('config.hparams', ['temp'], ['opt', 'temp'])),
    ({'core': []}, texts.VAL_INSTANCE('config.core', list, dict)),
    ({'custom': [1]}, texts.VAL_INSTANCE('config.custom[0]', int, dict)),
    ({'custom': 'tmt0'}, texts.VAL_INSTANCE('config.custom', str, list)),
    ({'custom': None}, texts.VAL_INSTANCE('config.custom', NoneType, list)),
    ({'custom': [{'type': 'tmt0'}]}, texts.VAL_DICT_DIFF_MISSING('config.custom[0]', ['data'], ['type', 'data'])),
    ({'custom': [{'type': 'other', 'data': {}}]}, texts.CONFIG_CUSTOM_UNKNOWN('config.custom[0].type', 'other', CUSTOM)),
    ({'custom': [{'type': 'tmt0', 'data': {'spread': 4}}] * 2}, texts.CONFIG_CUSTOM_DUPLICATE()),
    ({'custom': []}, texts.CONFIG_CUSTOM_MISSING("block 'tmt0'", 'tmt0')),
    ({'custon': {'probe': 1}}, texts.VAL_DICT_DIFF_EXTRA('config', ['custon'], ['core', 'hparams', 'modules', 'custom'])),
], ids = [
    'broken', 'list', 'missing-hparams', 'missing-core-keys', 'missing-temp', 'core-not-mapping',
    'custom-entry', 'custom-string', 'custom-null', 'custom-no-data', 'custom-unknown', 'custom-duplicate',
    'custom-missing-tmt0', 'extra-top'
])
def test_config_reject_invalid(mock_workspace: helpers.MockWorkspace, contents: str | dict[str, Any], message: str):
    if isinstance(contents, dict): contents = {**helpers.MockConfig().config.dump(), **contents}
    path = write_config(mock_workspace, contents)

    with helpers.fails(message): load_config(path)

@pytest.mark.parametrize(('section', 'key', 'value', 'message'), [
    ('core', 'dim', True, texts.VAL_INSTANCE('config.core.dim', bool, int)),
    ('core', 'layers', 1.5, texts.VAL_INSTANCE('config.core.layers', float, int)),
    ('tmt0', 'spread', '4', texts.VAL_INSTANCE('config.custom.tmt0.spread', str, int)),
    ('core', 'dim', 0, texts.VAL_NUMBER_POSITIVE('config.core.dim', 0, True)),
    ('core', 'layers', -1, texts.VAL_NUMBER_POSITIVE('config.core.layers', -1, True)),
    ('core', 'vocab', 0, texts.VAL_NUMBER_POSITIVE('config.core.vocab', 0, True)),
    ('tmt0', 'spread', 0, texts.VAL_NUMBER_POSITIVE('config.custom.tmt0.spread', 0, True)),
    ('modules', 'block', ['tmt0', 'missing-block'], texts.VAL_DICT_KEY('config.modules.block', 'missing-block', BLOCKS)),
    ('modules', 'loss', 'missing-loss', texts.VAL_DICT_KEY('config.modules.loss', 'missing-loss', LOSSES)),
    ('modules', 'block', 'tmt0', texts.VAL_INSTANCE('config.modules.block', str, list)),
    ('hparams', 'temp', True, texts.VAL_INSTANCE('config.hparams.temp', bool, float)),
    ('hparams', 'temp', '1', texts.VAL_INSTANCE('config.hparams.temp', str, float)),
    ('hparams', 'temp', -0.1, texts.VAL_NUMBER_POSITIVE('config.hparams.temp', -0.1, False)),
    ('hparams', 'temp', float('nan'), texts.VAL_NUMBER_POSITIVE('config.hparams.temp', float('nan'), False)),
    ('hparams', 'temp', float('inf'), texts.VAL_NUMBER_FINITE('config.hparams.temp', float('inf'))),
    ('hparams', 'temp', float('-inf'), texts.VAL_NUMBER_POSITIVE('config.hparams.temp', float('-inf'), False)),
    ('opt', 'lower', -1, texts.VAL_NUMBER_POSITIVE('config.hparams.opt.lower', -1, False)),
    ('opt', 'upper', -1, texts.VAL_NUMBER_POSITIVE('config.hparams.opt.upper', -1, False)),
    ('opt', 'rate', -0.1, texts.VAL_NUMBER_POSITIVE('config.hparams.opt.rate', -0.1, False)),
    ('opt', 'rate', float('nan'), texts.VAL_NUMBER_POSITIVE('config.hparams.opt.rate', float('nan'), False)),
    ('opt', 'rate', float('inf'), texts.VAL_NUMBER_FINITE('config.hparams.opt.rate', float('inf'))),
    ('opt', 'rate', float('-inf'), texts.VAL_NUMBER_POSITIVE('config.hparams.opt.rate', float('-inf'), False)),
    ('opt', 'lower', 120000, texts.CONFIG_BOUNDS()),
    ('modules', 'extra', 1, texts.VAL_DICT_DIFF_EXTRA('config.modules', ['extra'], ['block', 'loss'])),
    ('core', 'extra', 1, texts.VAL_DICT_DIFF_EXTRA('config.core', ['extra'], ['dim', 'layers', 'vocab'])),
    ('opt', 'extra', 1, texts.VAL_DICT_DIFF_EXTRA('config.hparams.opt', ['extra'], ['lower', 'upper', 'rate', 'warmup'])),
    ('tmt0', 'dim', 4, texts.VAL_DICT_DIFF_EXTRA('config.custom.tmt0', ['dim'], ['spread'])),
], ids = [
    'dim-bool', 'layers-float', 'spread-string', 'dim-zero', 'layers-negative', 'vocab-zero', 'spread-zero',
    'unknown-block', 'unknown-loss', 'block-type', 'temp-bool', 'temp-string', 'temp-negative', 'temp-nan',
    'temp-inf', 'temp-negative-inf', 'lower-negative', 'upper-negative', 'rate-negative',
    'rate-nan', 'rate-inf', 'rate-negative-inf', 'equal-bounds',
    'extra-modules', 'extra-core', 'extra-opt', 'custom-dim'
])
def test_config_rejects_grouped_fields(
    mock_workspace: helpers.MockWorkspace,
    section: str, key: str, value: Any, message: str
):
    # two layers, so a pattern of two blocks gets as far as the block names
    data = helpers.MockConfig().override({'core.layers': 2}).config.dump()
    sections = {
        'core': data['core'], 'modules': data['modules'], 'hparams': data['hparams'],
        'opt': data['hparams']['opt'], 'tmt0': data['custom'][0]['data']
    }
    sections[section][key] = value
    path = write_config(mock_workspace, data)

    with helpers.fails(message): load_config(path)

def test_config_accepts_zero_rate_and_temperature(mock_workspace: helpers.MockWorkspace):
    data = helpers.MockConfig().config.dump()
    data['hparams']['temp'] = 0.0
    data['hparams']['opt'] = {'lower': 0, 'upper': 1, 'rate': 0.0, 'warmup': None}

    config = load_config(write_config(mock_workspace, data))
    assert config.hparams.temp == 0.0
    assert config.hparams.opt == Opt(rate = 0.0, upper = 1, lower = 0)

@pytest.mark.parametrize('value', [0, 1], ids = ['zero', 'one'])
def test_config_whole_number_float_settings_load_as_float(mock_workspace: helpers.MockWorkspace, value: Any):
    data = helpers.MockConfig().config.dump()
    data['hparams']['temp'] = value
    data['hparams']['opt']['rate'] = value

    config = load_config(write_config(mock_workspace, data))
    assert type(config.hparams.temp) is float and config.hparams.temp == value
    assert type(config.hparams.opt.rate) is float and config.hparams.opt.rate == value
    # integer settings stay integers
    assert type(config.hparams.opt.upper) is int
    assert type(config.find(TMT0Config).spread) is int

@pytest.mark.parametrize(('value', 'message'), [
    (-1, texts.VAL_NUMBER_SEED('Seed', -1)),
    (2 ** 64, texts.VAL_NUMBER_SEED('Seed', 2 ** 64)),
    (1.5, texts.VAL_INSTANCE('Seed', float, int)),
    ('11', texts.VAL_INSTANCE('Seed', str, int | float)),
    (True, texts.VAL_INSTANCE('Seed', bool, int | float)),
], ids = ['low', 'high', 'float', 'string', 'bool'])
def test_seed_rejects_invalid_before_rng_changes(
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    value: Any, message: str
):
    import random
    from tmt.runtime.checkpoint import seed

    monkeypatch.setattr(random, 'seed', forbid_call)
    monkeypatch.setattr(mx.random, 'seed', forbid_call)
    with helpers.fails(message): seed(value)

def test_bpe_checkpoint_round_trip(
    mock_workspace: helpers.MockWorkspace, model_snapshot: helpers.SnapshotModel,
    assert_snapshots_match: helpers.AssertSnapshots, monkeypatch: pytest.MonkeyPatch
):
    import json
    from mlx.utils import tree_flatten
    from tmt.model.model import Model
    from tmt.runtime.checkpoint import load, preserve_seed, save, seed

    merges = [[97, 98]]
    with preserve_seed():
        seed(11)
        model = Model(helpers.MockConfig().config, merges)

    assert model.encoder.embed.weight.shape == (258, 4)
    assert model.decoder.decode.weight.shape == (258, 4)
    before = mx.array(model.encoder.embed.weight[257])
    mx.eval(before)
    gradients = []
    apply = model.optimizer.apply

    def capture(model: Model, grads: dict[str, Any]):
        gradients.append(dict(tree_flatten(grads))['encoder.embed.weight'][257].tolist())
        apply(model, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)
    model.train_step((257, 257, False))
    assert any(value != 0 for value in gradients[0])
    assert not mx.array_equal(before, model.encoder.embed.weight[257]).item()
    assert 257 in model.blocks[0].embedids.tolist()
    assert mx.any(model.blocks[0].dense_embedtrace()[257] != 0).item()
    model.train_step((257, 256, True))

    path = mock_workspace.get('bpe.safetensors')
    save(path, model, model.config, model.tokenizer.mergelist())
    _, metadata = mx.load(path, return_metadata = True)
    assert json.loads(metadata['tmt'])['tokenizer']['merges'] == merges
    loaded, config = load(path)
    assert config == model.config
    assert loaded.tokenizer.mergelist() == [(97, 98)]
    assert loaded.tokenizer.encode(b'abab') == [257, 257]
    assert model_snapshot(loaded) == model_snapshot(model)

    model.train_step((257, 97, False))
    loaded.train_step((257, 97, False))
    assert_snapshots_match(model_snapshot(loaded), model_snapshot(model))
    assert loaded.optimizer.opt.state['step'].item() == 3

@pytest.fixture
def saved_checkpoint(mock_workspace: helpers.MockWorkspace, model_create: helpers.CreateModel) -> SavedCheckpoint:
    from tmt.runtime import checkpoint

    model = model_create()
    path = mock_workspace.get(mock_workspace.checkpoint)
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    tensors = dict(mx.load(path))
    metadata = {'tmt': checkpoint.dump_headers(model.config, model.tokenizer.mergelist())}
    return path, model, tensors, metadata

@pytest.mark.parametrize(('payload', 'message'), [
    (b'', texts.VAL_EQUALITY('Checkpoint header length (truncated!)', 0, 8, False)),
    ((0).to_bytes(8, 'little'), texts.VAL_NUMBER_POSITIVE('Checkpoint header length', 0, True)),
    ((100).to_bytes(8, 'little') + b'{}', texts.VAL_NUMBER_BOUNDED('Checkpoint header length', 100, '<= 2')),
    ((1).to_bytes(8, 'little') + b'{', texts.CHECKPOINT_HEADER()),
    ((2).to_bytes(8, 'little') + b'[]', texts.VAL_INSTANCE('Checkpoint header', list, dict)),
    ((2).to_bytes(8, 'little') + b'{}', texts.VAL_ITER_NONEMPTY('Checkpoint header', False)),
    ((7).to_bytes(8, 'little') + b'{"x":1}', texts.VAL_INSTANCE('Checkpoint metadata', NoneType, dict)),
], ids = ['empty', 'zero-length', 'truncated', 'json', 'list', 'empty-object', 'metadata'])
def test_checkpoint_bad_envelope_precedes_model_and_read(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    payload: bytes, message: str
):
    from tmt.runtime import checkpoint

    path = mock_workspace.get('bad.safetensors')
    mock_workspace.write('bad.safetensors', payload)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    monkeypatch.setattr(mx, 'load', forbid_call)
    with helpers.fails(message): checkpoint.load(path)

@pytest.mark.parametrize(('mutation', 'message'), [
    ('no-tensors', texts.CHECKPOINT_NO_TENSORS()),
    ('bad-json', texts.CHECKPOINT_JSON()),
    ('version', texts.VAL_EQUALITY('Checkpoint version', '1.0', VERSION, False)),
    ('version-int', texts.VAL_INSTANCE('Checkpoint version', int, str)),
    ('model', texts.VAL_INSTANCE('Checkpoint model config', NoneType, dict)),
    ('tokenizer', texts.VAL_INSTANCE('Tokenizer metadata', NoneType, dict)),
    ('merges', texts.VAL_INSTANCE('Tokenizer merges', int, list | None)),
    ('dim', texts.VAL_INSTANCE('config.core.dim', bool, int)),
    ('vocab', texts.VAL_INSTANCE('core.vocab (Checkpoint model config)', NoneType, int | float)),
    ('block', texts.VAL_DICT_KEY('config.modules.block', 'unknown', BLOCKS)),
    ('loss', texts.VAL_DICT_KEY('config.modules.loss', 'unknown', LOSSES)),
], ids = ['no-tensors', 'json', 'version', 'version-int', 'model', 'tokenizer', 'merges', 'dim', 'vocab', 'block', 'loss'])
def test_checkpoint_bad_metadata_precedes_model_and_read(
    saved_checkpoint: SavedCheckpoint, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    mutation: str, message: str
):
    from tmt.runtime import checkpoint

    path, _, _, metadata = saved_checkpoint
    config = json.loads(metadata['tmt'])
    if mutation == 'version': config['version'] = '1.0'
    if mutation == 'version-int': config['version'] = 2
    if mutation == 'model': config['model'] = None
    if mutation == 'tokenizer': config['tokenizer'] = None
    if mutation == 'merges': config['tokenizer']['merges'] = 5
    if mutation == 'dim': config['model']['core']['dim'] = True
    if mutation == 'vocab': del config['model']['core']['vocab']
    if mutation == 'block': config['model']['modules']['block'] = ['unknown']
    if mutation == 'loss': config['model']['modules']['loss'] = 'unknown'
    meta = '{' if mutation == 'bad-json' else json.dumps(config)
    envelope = {'__metadata__': {'tmt': meta}}
    if mutation != 'no-tensors': envelope['dummy'] = {}
    raw = json.dumps(envelope).encode()
    path.write_bytes(len(raw).to_bytes(8, 'little') + raw)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    monkeypatch.setattr(mx, 'load', forbid_call)
    with helpers.fails(message) as info: checkpoint.load(path)
    if mutation == 'dim': assert str(info.value).endswith(f'(in {path})')

def test_checkpoint_vocab_mismatch_precedes_read(
    saved_checkpoint: SavedCheckpoint, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    from tmt.runtime import checkpoint

    path, _, tensors, metadata = saved_checkpoint
    config = json.loads(metadata['tmt'])
    config['model']['core']['vocab'] = 258  # one merge's worth, but the checkpoint holds none
    mx.save_safetensors(path, tensors, metadata = {'tmt': json.dumps(config)})

    monkeypatch.setattr(mx, 'load', forbid_call)
    with helpers.fails(texts.CONFIG_VOCAB(258, 257)):
        checkpoint.load(path)

def test_checkpoint_save_rejects_other_config(
    mock_workspace: helpers.MockWorkspace, model_create: helpers.CreateModel
):
    from tmt.runtime import checkpoint

    settings = helpers.MockConfig().config
    model = model_create()
    assert model.config == settings.replace('core', vocab = 257)

    path = mock_workspace.get(mock_workspace.checkpoint)
    with helpers.fails(texts.CHECKPOINT_CONFIG()):
        checkpoint.save(path, model, settings, None)
    assert not path.exists()

@pytest.mark.parametrize(('fault', 'message'), [
    ('missing', lambda names: texts.VAL_DICT_DIFF_MISSING('checkpoint tensors', ['m.decoder.decode.weight'], names)),
    ('extra', lambda names: texts.VAL_DICT_DIFF_EXTRA('checkpoint tensors', ['m.unexpected'], names)),
    ('shape', texts.VAL_ARR_SHAPE('checkpoint tensors: m.decoder.decode.weight', (1, ), (257, 4))),
    ('dtype', texts.VAL_ARR_DTYPE('checkpoint tensors: m.decoder.decode.weight', mx.int32, mx.float32)),
    ('optimizer-dtype', texts.VAL_ARR_DTYPE('checkpoint tensors: o.decoder.decode.weight.m', mx.int32, mx.float32)),
    ('truncated', texts.CHECKPOINT_INVALID()),
    ('trace-rank', texts.VAL_ARR_SHAPE('checkpoint tensors: m.blocks.0.embedids', (1, 1), (None, ))),
    ('trace-shape', texts.VAL_ARR_SHAPE('checkpoint tensors: m.blocks.0.embedrows', (1, 5), (None, 4))),
    ('trace-dtype', texts.VAL_ARR_DTYPE('checkpoint tensors: m.blocks.0.embedids', mx.float32, mx.int32)),
    ('trace-length', texts.VAL_EQUALITY('TMT0 embedding trace IDs and rows', 1, 0, False)),
    ('trace-duplicate', texts.VAL_ITER_LENGTH('Unique TMT0 embedding trace IDs', 2, 1)),
    ('trace-range', texts.VAL_NUMBER_BOUNDED('Unique TMT0 embedding trace IDs[0]', 257, '< 257')),
], ids = [
    'missing', 'extra', 'shape', 'dtype', 'optimizer-dtype', 'truncated',
    'trace-rank', 'trace-shape', 'trace-dtype', 'trace-length', 'trace-duplicate', 'trace-range',
])
def test_checkpoint_bad_tensors(
    saved_checkpoint: SavedCheckpoint, monkeypatch: pytest.MonkeyPatch,
    fault: str, message: str | Callable[[list[str]], str]
):
    from tmt.runtime import checkpoint

    path, _, tensors, metadata = saved_checkpoint
    if callable(message): message = message(list(tensors))

    key = 'm.decoder.decode.weight'
    optimizer_key = 'o.decoder.decode.weight.m'
    ids, rows = 'm.blocks.0.embedids', 'm.blocks.0.embedrows'
    trace_values = {'trace-length': [0], 'trace-duplicate': [0, 0], 'trace-range': [257]}
    match fault:
        case 'missing': tensors.pop(key)
        case 'extra': tensors['m.unexpected'] = mx.array([1])
        case 'shape': tensors[key] = mx.zeros((1, ), dtype = tensors[key].dtype)
        case 'dtype': tensors[key] = tensors[key].astype(mx.int32)
        case 'optimizer-dtype': tensors[optimizer_key] = tensors[optimizer_key].astype(mx.int32)
        case 'trace-rank': tensors[ids] = mx.zeros((1, 1), dtype = tensors[ids].dtype)
        case 'trace-shape':
            tensors[rows] = mx.zeros((1, tensors[rows].shape[1] + 1), dtype = tensors[rows].dtype)
        case 'trace-dtype': tensors[ids] = tensors[ids].astype(mx.float32)
        case 'trace-length' | 'trace-duplicate' | 'trace-range':
            values = trace_values[fault]
            tensors[ids] = mx.array(values, dtype = tensors[ids].dtype)
            count = 0 if fault == 'trace-length' else len(values)
            tensors[rows] = mx.zeros((count, tensors[rows].shape[1]), dtype = tensors[rows].dtype)
    mx.save_safetensors(path, tensors, metadata = metadata)
    if fault == 'truncated': path.write_bytes(path.read_bytes()[:-1])
    if fault not in trace_values:
        def reject_update(*args, **kwargs): pytest.fail('installed invalid tensors')
        monkeypatch.setattr(checkpoint.model.Model, 'update', reject_update)
    with helpers.fails(message): checkpoint.load(path)

@pytest.mark.parametrize(('exists', 'failure'), [
    (False, 'write'), (True, 'write'),
    (False, 'interrupt'), (True, 'interrupt'),
    (False, 'fsync'), (True, 'fsync'),
    (False, 'replace'), (True, 'replace'),
    (True, 'chmod'),
], ids = [
    'write-new', 'write-existing', 'interrupt-new', 'interrupt-existing',
    'fsync-new', 'fsync-existing', 'replace-new', 'replace-existing', 'chmod-existing'
])
def test_checkpoint_atomic_failure(
    saved_checkpoint: SavedCheckpoint, monkeypatch: pytest.MonkeyPatch,
    exists: bool, failure: str
):
    import stat
    from tmt.runtime import checkpoint

    original_path, model, _, _ = saved_checkpoint
    path = original_path if exists else original_path.with_name('new.safetensors')
    if failure == 'chmod':
        path.chmod(0o640)
    original = path.read_bytes() if exists else None
    entries = set(path.parent.iterdir())
    error = {'interrupt': KeyboardInterrupt, 'chmod': PermissionError}.get(failure, OSError)
    message = 'injected chmod failure' if failure == 'chmod' else 'injected failure'

    def fail(*args, **kwargs):
        raise error(message)

    def fail_write(destination, *args, **kwargs):
        Path(destination).write_bytes(b'partial')
        fail()

    with monkeypatch.context() as patch:
        if failure in ('write', 'interrupt'):
            patch.setattr(mx, 'save_safetensors', fail_write)
        else:
            patch.setattr(checkpoint.os, failure, fail)
        with pytest.raises(error, match = message):
            checkpoint.save(path, model, model.config, model.tokenizer.mergelist())

    assert set(path.parent.iterdir()) == entries
    assert path.read_bytes() == original if exists else not path.exists()
    if failure == 'chmod':
        assert stat.S_IMODE(path.stat().st_mode) == 0o640

@pytest.mark.parametrize('mode', [0o200, 0o600, 0o640, 0o644, 0o660])
def test_checkpoint_replaces_file(saved_checkpoint: SavedCheckpoint, model_snapshot: helpers.SnapshotModel, mode: int):
    import stat
    from tmt.runtime import checkpoint

    path, model, _, _ = saved_checkpoint
    original = path.read_bytes()
    path.chmod(mode)
    model.train_step((65, 66, False))
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    assert stat.S_IMODE(path.stat().st_mode) == mode
    path.chmod(0o600)
    assert path.read_bytes() != original
    loaded, _ = checkpoint.load(path)
    assert model_snapshot(loaded) == model_snapshot(model)
    assert list(path.parent.iterdir()) == [path]

@pytest.mark.parametrize('failure', [None, 'constructor', 'read', 'validation', 'interrupt'])
def test_checkpoint_load_rng(saved_checkpoint: SavedCheckpoint, monkeypatch: pytest.MonkeyPatch, failure: str | None):
    import random
    from tmt.runtime import checkpoint

    path, _, tensors, metadata = saved_checkpoint
    if failure == 'constructor':
        create = checkpoint.model.Model
        def fail(*args, **kwargs):
            create(*args, **kwargs)
            raise ValueError('injected constructor failure')
        monkeypatch.setattr(checkpoint.model, 'Model', fail)
    if failure in ('read', 'interrupt'):
        def fail(*args, **kwargs):
            raise (KeyboardInterrupt if failure == 'interrupt' else ValueError)('injected read failure')
        monkeypatch.setattr(mx, 'load', fail)
    if failure == 'validation':
        tensors.pop(next(iter(tensors)))
        mx.save_safetensors(path, tensors, metadata = metadata)
    random.seed(817)
    random.random()
    python_state = random.getstate()
    expected_python = random.random()
    random.setstate(python_state)
    mx.random.seed(913)
    pending = mx.random.uniform(shape = (3,))
    mlx_state = mx.array(mx.random.state[0])
    mx.eval(mlx_state)
    expected = mx.random.normal(shape = (5,))
    mx.random.state[0][...] = mlx_state
    if failure is None: checkpoint.load(path)
    else:
        with pytest.raises(KeyboardInterrupt if failure == 'interrupt' else (ValueError if failure == 'constructor' else TMTError)): checkpoint.load(path)
    assert random.getstate() == python_state
    assert mx.array_equal(mx.random.state[0], mlx_state).item()
    assert random.random() == expected_python
    assert mx.array_equal(mx.random.normal(shape = (5,)), expected).item()
    pending_expected = mx.random.uniform(shape = (3,), key = mx.random.split(mx.random.key(913))[1])
    assert mx.array_equal(pending, pending_expected).item()

def test_checkpoint_load_compiled_rng(saved_checkpoint: SavedCheckpoint):
    from tmt.runtime import checkpoint

    path, _, _, _ = saved_checkpoint
    draw = mx.compile(lambda: mx.random.uniform(shape = (5,)), inputs = [mx.random.state], outputs = [mx.random.state])
    mx.random.seed(817)
    expected = draw().tolist()
    mx.random.seed(817)
    checkpoint.load(path)
    assert draw().tolist() == expected
