from __future__ import annotations
import pytest

from pathlib import Path
import json

from tmt.runtime.checkpoint import load_config, validate_config
from tmt.util.configs import DEFAULT_CONFIG, group_config, ungroup_config
from tmt.util.base.errors import TMTError
from tmt.util.base.types import tuplify

def test_config_grouping():
    assert group_config(DEFAULT_CONFIG) == {
        'core': {
            'modules': {'block': DEFAULT_CONFIG['block'], 'loss': DEFAULT_CONFIG['loss']},
            'dimensions': {
                'dim': DEFAULT_CONFIG['dim'],
                'layers': DEFAULT_CONFIG['layers'],
                'spread': DEFAULT_CONFIG['spread']
            }
        },
        'hparams': {
            'opt': {
                'lower': DEFAULT_CONFIG['lr'][0],
                'upper': DEFAULT_CONFIG['lr'][1],
                'rate': DEFAULT_CONFIG['lr'][2]
            },
            'temp': DEFAULT_CONFIG['temp']
        },
        'custom': {}
    }

@pytest.mark.parametrize(('custom'), [
    {'opensource': 1},
    {'opensource': (1, 'tmt is open source!')},
    {'opensource': {'why': 'because open source is better', 'open source forever?': True, 'old': (1, 'tmt is open source!')}}
], ids = [
    'scalar', 'tuple', 'dict'
])
def test_config_save_load(tmp_path, custom):
    config = {**DEFAULT_CONFIG, **custom}
    path: Path = tmp_path / 'model.json'

    path.write_text(json.dumps(group_config(validate_config(config))))
    assert load_config(path) == config

    loaded: dict = tuplify(json.loads(path.read_text()))

    assert loaded['custom'] == custom
    loaded['custom'] = {}

    assert ungroup_config(loaded) == DEFAULT_CONFIG

@pytest.mark.parametrize(('contents', 'message'), [
    ('{', 'invalid JSON data'),
    ('[]', 'Config json'),
    ('{"core": {}}', "having missing keys 'hparams'"),
    ({'core': {}}, "having missing keys"),
    ({'hparams': {'opt': {}}}, "having missing keys 'temp'"),
    ({'core': []}, 'Expected type collections.abc.Mapping'),
    ({'custom': [1]}, 'Expected type dict for config'),
    ({'custom': 'dim'}, 'Expected type dict for config.custom'),
    ({'custom': None}, 'Expected type dict for config.custom'),
    ({'custon': {'probe': 1}}, "having extra keys 'custon'"),
], ids = [
    'broken', 'list', 'missing-hparams', 'missing-core-keys', 'missing-temp', 'core-not-mapping',
    'custom-list', 'custom-string', 'custom-null', 'extra-top'
])
def test_config_reject_invalid(tmp_path, contents, message):
    path: Path = tmp_path / 'model.json'
    if isinstance(contents, dict):
        contents = json.dumps({**group_config(DEFAULT_CONFIG), **contents})
    path.write_text(contents)

    with pytest.raises(TMTError, match = message):
        load_config(path)

@pytest.mark.parametrize(('group', 'key', 'value', 'message'), [
    ('dimensions', 'dim', True, 'type mismatch.*dim'),
    ('dimensions', 'layers', 1.5, 'type mismatch.*layers'),
    ('dimensions', 'spread', '4', 'type mismatch.*spread'),
    ('dimensions', 'dim', 0, 'Expected positive number > 0'),
    ('dimensions', 'layers', -1, 'Expected positive number > 0'),
    ('dimensions', 'spread', 0, 'Expected positive number > 0'),
    ('modules', 'block', 'missing-block', 'unknown key.*missing-block'),
    ('modules', 'loss', 'missing-loss', 'unknown key.*missing-loss'),
    ('modules', 'block', 1, 'type mismatch.*block'),
    ('hparams', 'temp', True, 'type mismatch.*temp'),
    ('hparams', 'temp', '1', 'type mismatch.*temp'),
    ('hparams', 'temp', -0.1, 'Expected nonnegative number >= 0'),
    ('hparams', 'temp', float('nan'), 'Expected nonnegative number >= 0'),
    ('hparams', 'temp', float('inf'), 'Expected finite number'),
    ('hparams', 'temp', float('-inf'), 'Expected nonnegative number >= 0'),
    ('opt', 'lower', -1, 'Expected nonnegative number >= 0'),
    ('opt', 'upper', -1, 'Expected nonnegative number >= 0'),
    ('opt', 'rate', -0.1, 'Expected nonnegative number >= 0'),
    ('opt', 'rate', float('nan'), 'Expected nonnegative number >= 0'),
    ('opt', 'rate', float('inf'), 'Expected finite number'),
    ('opt', 'rate', float('-inf'), 'Expected nonnegative number >= 0'),
    ('opt', 'lower', 120000, 'Expected number within bounds.*for Learning rate bounds'),
    ('modules', 'extra', 1, 'extra keys.*extra'),
    ('dimensions', 'extra', 1, 'extra keys.*extra'),
    ('opt', 'extra', 1, 'extra keys.*extra'),
    ('custom', 'dim', 'override', '(should not override base config)'),
    ('custom', 'block', 'override', '(should not override base config)'),
    ('custom', 'temp', 'override', '(should not override base config)'),
    ('custom', 'lr', 'override', '(should not override base config)'),
], ids = [
    'dim-bool', 'layers-float', 'spread-string', 'dim-zero', 'layers-negative', 'spread-zero',
    'unknown-block', 'unknown-loss', 'block-type', 'temp-bool', 'temp-string', 'temp-negative', 'temp-nan',
    'temp-inf', 'temp-negative-inf', 'lower-negative', 'upper-negative', 'rate-negative',
    'rate-nan', 'rate-inf', 'rate-negative-inf', 'equal-bounds',
    'extra-modules', 'extra-dimensions', 'extra-opt',
    'custom-dim', 'custom-block', 'custom-temp', 'custom-lr'
])
def test_config_rejects_grouped_fields(tmp_path, group, key, value, message):
    data = group_config(DEFAULT_CONFIG)
    groups = {
        **data['core'], 'hparams': data['hparams'],
        'opt': data['hparams']['opt'], 'custom': data['custom']
    }
    groups[group][key] = value
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    with pytest.raises(TMTError, match = message):
        load_config(path)

@pytest.mark.parametrize('lr', [(1, 2), (1, 2, 0.001, 4)], ids = ['short', 'long'])
def test_config_rejects_lr_length(lr):
    with pytest.raises(TMTError, match = 'Expected number within bounds.*for Config key \'lr\', instead of invalid number'):
        validate_config({**DEFAULT_CONFIG, 'lr': lr})

def test_config_accepts_zero_rate_and_temperature(tmp_path):
    data = group_config(DEFAULT_CONFIG)
    data['hparams']['temp'] = 0.0
    data['hparams']['opt'] = {'lower': 0, 'upper': 1, 'rate': 0.0}
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    config = load_config(path)
    assert config['temp'] == 0.0
    assert config['lr'] == (0, 1, 0.0)

@pytest.mark.parametrize('value', [0, 1], ids = ['zero', 'one'])
def test_config_whole_number_temperature_loads_as_float(tmp_path, value):
    data = group_config(DEFAULT_CONFIG)
    data['hparams']['temp'] = value
    data['custom'] = {'count': value}
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    config = load_config(path)
    assert type(config['temp']) is float and config['temp'] == value
    # a custom key has no float default, so its whole number stays an integer
    assert type(config['count']) is int

@pytest.mark.parametrize('value', [-1, 2 ** 64, 1.5, '11', True])
def test_seed_rejects_invalid_before_rng_changes(value, monkeypatch: pytest.MonkeyPatch, forbid_call):
    import random
    import mlx.core as mx
    from tmt.runtime.checkpoint import seed

    monkeypatch.setattr(random, 'seed', forbid_call)
    monkeypatch.setattr(mx.random, 'seed', forbid_call)
    with pytest.raises(TMTError, match = 'Seed'):
        seed(value)

def test_bpe_checkpoint_round_trip(tmp_path, model_settings, model_snapshot, assert_snapshots_match, monkeypatch):
    import json
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from tmt.model.model import Model
    from tmt.runtime.checkpoint import load, preserve_seed, save, seed

    merges = [[97, 98]]
    with preserve_seed():
        seed(11)
        model = Model(model_settings, merges)

    assert model.encoder.embed.weight.shape == (258, 4)
    assert model.decoder.decode.weight.shape == (258, 4)
    before = mx.array(model.encoder.embed.weight[257])
    mx.eval(before)
    gradients = []
    apply = model.optimizer.apply

    def capture(model, grads):
        gradients.append(dict(tree_flatten(grads))['encoder.embed.weight'][257].tolist())
        apply(model, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)
    model.train_step((257, 257, False))
    assert any(value != 0 for value in gradients[0])
    assert not mx.array_equal(before, model.encoder.embed.weight[257]).item()
    assert 257 in model.blocks[0].embedids.tolist()
    assert mx.any(model.blocks[0].dense_embedtrace()[257] != 0).item()
    model.train_step((257, 256, True))

    path = tmp_path / 'bpe.safetensors'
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
def saved_checkpoint(tmp_path, model_create):
    import mlx.core as mx
    from tmt.runtime import checkpoint

    model = model_create()
    path = tmp_path / 'model.safetensors'
    checkpoint.save(path, model, model.config, model.tokenizer.mergelist())
    tensors = dict(mx.load(path))
    metadata = {'tmt': checkpoint.dump_headers(model.config, model.tokenizer.mergelist())}
    return path, model, tensors, metadata

@pytest.mark.parametrize(('payload', 'message'), [
    (b'', 'Checkpoint header length \\(truncated!\\)'),
    ((0).to_bytes(8, 'little'), 'Checkpoint header length'),
    ((100).to_bytes(8, 'little') + b'{}', 'Checkpoint header length'),
    ((1).to_bytes(8, 'little') + b'{', 'Failed to decode checkpoint header'),
    ((2).to_bytes(8, 'little') + b'[]', 'Checkpoint header'),
    ((2).to_bytes(8, 'little') + b'{}', 'Checkpoint header object'),
    ((7).to_bytes(8, 'little') + b'{"x":1}', 'Checkpoint metadata'),
], ids = ['empty', 'zero-length', 'truncated', 'json', 'list', 'empty-object', 'metadata'])
def test_checkpoint_bad_envelope_precedes_model_and_read(tmp_path, monkeypatch: pytest.MonkeyPatch, forbid_call, payload, message):
    import mlx.core as mx
    from tmt.runtime import checkpoint

    path = tmp_path / 'bad.safetensors'
    path.write_bytes(payload)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    monkeypatch.setattr(mx, 'load', forbid_call)
    with pytest.raises(TMTError, match = message):
        checkpoint.load(path)

@pytest.mark.parametrize(('mutation', 'message'), [
    ('no-tensors', 'Checkpoint has no valid tensors'), ('bad-json', 'invalid JSON'),
    ('version', 'version'), ('model', 'model config'), ('tokenizer', 'Tokenizer metadata'),
    ('merges', 'Tokenizer merges'),
    ('block', "Expected valid keys in 'tmt0'.*unknown key 'unknown'"), ('loss', "Expected valid keys in 'ceonly'.*unknown key 'unknown'"),
], ids = ['no-tensors', 'json', 'version', 'model', 'tokenizer', 'merges', 'block', 'loss'])
def test_checkpoint_bad_metadata_precedes_model_and_read(saved_checkpoint, monkeypatch: pytest.MonkeyPatch, forbid_call, mutation, message):
    import mlx.core as mx
    from tmt.runtime import checkpoint

    path, _, _, metadata = saved_checkpoint
    config = json.loads(metadata['tmt'])
    if mutation == 'version': config['version'] = 1
    if mutation == 'model': config['model'] = None
    if mutation == 'tokenizer': config['tokenizer'] = None
    if mutation == 'merges': config['tokenizer']['merges'] = 5
    if mutation in ('block', 'loss'): config['model'][mutation] = 'unknown'
    meta = '{' if mutation == 'bad-json' else json.dumps(config)
    envelope = {'__metadata__': {'tmt': meta}}
    if mutation != 'no-tensors': envelope['dummy'] = {}
    raw = json.dumps(envelope).encode()
    path.write_bytes(len(raw).to_bytes(8, 'little') + raw)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    monkeypatch.setattr(mx, 'load', forbid_call)
    with pytest.raises(TMTError, match = message): checkpoint.load(path)

@pytest.mark.parametrize(('fault', 'message'), [
    ('missing', '(?s)missing keys.*decoder.decode.weight'),
    ('extra', '(?s)extra keys.*m.unexpected'),
    ('shape', '(?s)decoder.decode.weight.*Expected matching array shape/dtype'),
    ('dtype', '(?s)decoder.decode.weight.*Expected matching array shape/dtype'),
    ('optimizer-dtype', '(?s)o.decoder.decode.weight.m.*Expected matching array shape/dtype'),
    ('truncated', 'invalid checkpoint'),
    ('trace-rank', '(?s)embedids.*Expected matching array shape/dtype'),
    ('trace-shape', '(?s)embedrows.*Expected matching array shape/dtype'),
    ('trace-dtype', '(?s)embedids.*Expected matching array shape/dtype'),
    ('trace-length', 'Expected equal objects a == b for TMT0 embedding trace IDs and rows'),
    ('trace-duplicate', 'Expected matching length 1 for Unique TMT0 embedding trace IDs'),
    ('trace-range', 'Expected number within bounds.*instead of invalid number'),
], ids = [
    'missing', 'extra', 'shape', 'dtype', 'optimizer-dtype', 'truncated',
    'trace-rank', 'trace-shape', 'trace-dtype', 'trace-length', 'trace-duplicate', 'trace-range',
])
def test_checkpoint_bad_tensors(saved_checkpoint, monkeypatch: pytest.MonkeyPatch, fault, message):
    import mlx.core as mx
    from tmt.runtime import checkpoint

    path, _, tensors, metadata = saved_checkpoint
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
    with pytest.raises(TMTError, match = message): checkpoint.load(path)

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
def test_checkpoint_atomic_failure(saved_checkpoint, monkeypatch: pytest.MonkeyPatch, exists, failure):
    import stat
    import mlx.core as mx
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
def test_checkpoint_replaces_file(saved_checkpoint, model_snapshot, mode):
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
def test_checkpoint_load_rng(saved_checkpoint, monkeypatch: pytest.MonkeyPatch, failure):
    import random
    import mlx.core as mx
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

def test_checkpoint_load_compiled_rng(saved_checkpoint):
    import mlx.core as mx
    from tmt.runtime import checkpoint

    path, _, _, _ = saved_checkpoint
    draw = mx.compile(lambda: mx.random.uniform(shape = (5,)), inputs = [mx.random.state], outputs = [mx.random.state])
    mx.random.seed(817)
    expected = draw().tolist()
    mx.random.seed(817)
    checkpoint.load(path)
    assert draw().tolist() == expected
