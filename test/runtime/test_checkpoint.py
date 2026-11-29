import pytest

from pathlib import Path
import json

from tmt.runtime.checkpoint import DEFAULT_CONFIG, load_config, group_config, ungroup_config
from tmt.util.validation import ValidationError, tuplify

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

    path.write_text(json.dumps(group_config(config)))
    assert load_config(path) == config

    loaded: dict = tuplify(json.loads(path.read_text()))

    assert loaded['custom'] == custom
    loaded['custom'] = {}

    assert ungroup_config(loaded) == DEFAULT_CONFIG

@pytest.mark.parametrize(('contents', 'message'), [
    ('{', 'invalid json in path'),
    ('[]', 'config json'),
    ('{"core": {}}', 'grouped config.*has missing keys.*hparams'),
    ({'core': {}}, 'grouped config -> core.*has missing keys'),
    ({'hparams': {'opt': {}}}, 'grouped config -> hparams.*has missing keys.*temp'),
    ({'core': []}, 'mapping should be of type'),
], ids = [
    'broken', 'list', 'missing-hparams', 'missing-core-keys', 'missing-temp', 'core-not-mapping'
])
def test_config_reject_invalid(tmp_path, contents, message):
    path: Path = tmp_path / 'model.json'
    if isinstance(contents, dict):
        contents = json.dumps({**group_config(DEFAULT_CONFIG), **contents})
    path.write_text(contents)

    with pytest.raises(ValidationError, match = message):
        load_config(path)


@pytest.mark.parametrize(('group', 'key', 'value', 'message'), [
    ('dimensions', 'dim', True, 'type mismatch.*dim'),
    ('dimensions', 'layers', 1.5, 'type mismatch.*layers'),
    ('dimensions', 'spread', '4', 'type mismatch.*spread'),
    ('dimensions', 'dim', 0, 'positive'),
    ('dimensions', 'layers', -1, 'positive'),
    ('dimensions', 'spread', 0, 'positive'),
    ('modules', 'block', 'missing-block', 'unknown key.*missing-block'),
    ('modules', 'loss', 'missing-loss', 'unknown key.*missing-loss'),
    ('modules', 'block', 1, 'type mismatch.*block'),
    ('hparams', 'temp', 1, 'type mismatch.*temp'),
    ('hparams', 'temp', -0.1, 'positive'),
    ('hparams', 'temp', float('nan'), 'positive'),
    ('hparams', 'temp', float('inf'), 'finite'),
    ('hparams', 'temp', float('-inf'), 'positive'),
    ('opt', 'lower', -1, 'positive'),
    ('opt', 'upper', -1, 'positive'),
    ('opt', 'rate', -0.1, 'positive'),
    ('opt', 'rate', float('nan'), 'positive'),
    ('opt', 'rate', float('inf'), 'finite'),
    ('opt', 'rate', float('-inf'), 'positive'),
    ('opt', 'lower', 120000, 'invalid learning rate bounds'),
], ids = [
    'dim-bool', 'layers-float', 'spread-string', 'dim-zero', 'layers-negative', 'spread-zero',
    'unknown-block', 'unknown-loss', 'block-type', 'temp-type', 'temp-negative', 'temp-nan',
    'temp-inf', 'temp-negative-inf', 'lower-negative', 'upper-negative', 'rate-negative',
    'rate-nan', 'rate-inf', 'rate-negative-inf', 'equal-bounds'
])
def test_config_rejects_invalid_values(tmp_path, group, key, value, message):
    data = group_config(DEFAULT_CONFIG)
    target = data['hparams'] if group == 'hparams' else (
        data['hparams']['opt'] if group == 'opt' else data['core'][group]
    )
    target[key] = value
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match = message):
        load_config(path)


def test_config_accepts_zero_rate_and_temperature(tmp_path):
    data = group_config(DEFAULT_CONFIG)
    data['hparams']['temp'] = 0.0
    data['hparams']['opt'] = {'lower': 0, 'upper': 1, 'rate': 0.0}
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    config = load_config(path)
    assert config['temp'] == 0.0
    assert config['lr'] == (0, 1, 0.0)


@pytest.mark.parametrize(('group', 'key'), [
    ('modules', 'extra'), ('dimensions', 'extra'), ('opt', 'extra')
])
def test_config_rejects_extra_group_fields(tmp_path, group, key):
    data = group_config(DEFAULT_CONFIG)
    target = data['hparams']['opt'] if group == 'opt' else data['core'][group]
    target[key] = 1
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match = 'extra keys.*extra'):
        load_config(path)


@pytest.mark.parametrize('key', ['dim', 'block', 'temp', 'lr'])
def test_config_rejects_custom_base_collision(tmp_path, key):
    data = group_config(DEFAULT_CONFIG)
    data['custom'][key] = 'override'
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match = 'custom model config attempts to override'):
        load_config(path)


@pytest.mark.parametrize('value', [-1, 2 ** 64, 1.5, '11'])
def test_seed_rejects_invalid_before_rng_changes(value, monkeypatch, forbid_call):
    import random
    import mlx.core as mx
    from tmt.runtime.checkpoint import seed

    monkeypatch.setattr(random, 'seed', forbid_call)
    monkeypatch.setattr(mx.random, 'seed', forbid_call)
    with pytest.raises(ValidationError, match = 'seed'):
        seed(value)


def test_bpe_checkpoint_round_trip(tmp_path, model_settings, model_snapshot, monkeypatch):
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
    assert model_snapshot(loaded) == model_snapshot(model)
    assert loaded.optimizer.opt.state['step'].item() == 3
