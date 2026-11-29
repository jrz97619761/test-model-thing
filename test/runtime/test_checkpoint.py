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
