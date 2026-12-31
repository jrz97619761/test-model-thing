from __future__ import annotations
import dataclasses
import itertools
import json

from typing import Any
from collections.abc import Callable

import pytest

import helpers.util as helpers

from tmt.util import configs
from tmt.util.configs import DEFAULT_CONFIG, DEFAULT_GRID, Config, TMT0Config
from tmt.util.base.errors import TMTError

# parse and dump

@pytest.mark.parametrize('config', [
    DEFAULT_CONFIG,
    DEFAULT_CONFIG.replace('core', vocab = 257),
    Config(DEFAULT_CONFIG.core, DEFAULT_CONFIG.hparams, DEFAULT_CONFIG.modules),
    DEFAULT_CONFIG.replace('modules', block = ('tmt0', 'tmt0', 'tmt0', 'swa')),
], ids = ['default', 'vocab', 'no-custom', 'pattern'])
def test_config_round_trip(config: Config):
    data = json.loads(json.dumps(config.dump()))
    assert Config.parse(data) == config
    assert ('vocab' in data['core']) == (config.core.vocab is not None)

def test_config_dump_shape():
    assert DEFAULT_CONFIG.dump() == {
        'core': {'dim': 512, 'layers': 16},
        'hparams': {'opt': {'rate': 0.0005, 'upper': 120000, 'lower': 40000}, 'temp': 0.75},
        'modules': {'block': ['tmt0'], 'loss': 'tmt0'},
        'custom': [{'type': 'tmt0', 'data': {'spread': 32}}]
    }

def test_config_custom_is_optional():
    data = DEFAULT_CONFIG.dump()
    del data['custom']
    assert Config.parse(data).custom == ()

@pytest.mark.parametrize(('change', 'message'), [
    (lambda data: data['hparams'].pop('temp'), "for config.hparams, instead of having missing keys 'temp'"),
    (lambda data: data['modules'].update(spread = 32), "for config.modules, instead of having extra keys 'spread'"),
    (lambda data: data['core'].update(layers = True), 'config\\.core\\.layers should be a number, not a boolean'),
    (lambda data: data['custom'].append({'type': 'other', 'data': {}}), "'other' is not a known custom format"),
    (lambda data: data['custom'].append({'type': 'tmt0', 'data': {'spread': 8}}), 'config\\.custom should hold each type at most once'),
    (lambda data: data['hparams']['opt'].update(upper = 40000), 'config\\.hparams\\.opt\\.upper should be above config\\.hparams\\.opt\\.lower'),
    (lambda data: data['modules'].update(block = 'tmt0'), 'Expected type list for config.modules.block'),
    (lambda data: data['modules'].update(block = ['tmt0', 1]), 'Expected type str for config.modules.block\\[1\\]'),
    (lambda data: data['modules'].update(block = []), 'config\\.modules\\.block should name at least one block'),
    (
        lambda data: data['modules'].update(block = ['tmt0'] * 3),
        'config\\.core\\.layers \\(16\\) should be a multiple of the length of config\\.modules\\.block \\(3\\)'
    ),
], ids = ['missing', 'extra', 'bool', 'custom-unknown', 'custom-duplicate', 'bounds', 'block-string', 'block-item', 'block-empty', 'block-layers'])
def test_config_parse_rejects(change: Callable[[dict[str, Any]], Any], message: str):
    data = DEFAULT_CONFIG.dump()
    change(data)
    with pytest.raises(TMTError, match = message): Config.parse(data)

@pytest.mark.parametrize(('block', 'layers', 'stack'), [
    (('tmt0', ), 3, ('tmt0', 'tmt0', 'tmt0')),
    (('tmt0', 'swa'), 4, ('tmt0', 'swa', 'tmt0', 'swa')),
    (('tmt0', 'tmt0', 'swa'), 3, ('tmt0', 'tmt0', 'swa')),
], ids = ['single', 'repeat', 'once'])
def test_config_stack(block: tuple[str, ...], layers: int, stack: tuple[str, ...]):
    assert DEFAULT_CONFIG.replace('core', layers = layers).replace('modules', block = block).stack == stack

def test_config_find_and_replace():
    assert DEFAULT_CONFIG.find(TMT0Config) == TMT0Config(spread = 32)
    assert Config(DEFAULT_CONFIG.core, DEFAULT_CONFIG.hparams, DEFAULT_CONFIG.modules).find(TMT0Config) is None

    changed = DEFAULT_CONFIG.replace('hparams', temp = 0.5)
    assert changed.hparams.temp == 0.5 and changed.hparams.opt == DEFAULT_CONFIG.hparams.opt
    assert (changed.core, changed.modules, changed.custom) == (DEFAULT_CONFIG.core, DEFAULT_CONFIG.modules, DEFAULT_CONFIG.custom)
    assert DEFAULT_CONFIG.hparams.temp == 0.75

# grid

def test_grid_axes_default():
    assert configs.grid_axes(DEFAULT_GRID, DEFAULT_CONFIG) == {
        ('core', 'dim'): [512, 1024],
        ('core', 'layers'): [16],
        ('modules', 'block'): [['tmt0']],
        ('modules', 'loss'): ['tmt0'],
        ('custom', 'tmt0', 'spread'): [32],
        ('seed', ): [11, 22]
    }

@pytest.mark.parametrize(('grid', 'config', 'message'), [
    ({'core': {'dimm': [4]}}, DEFAULT_CONFIG, "sweep grid key 'core\\.dimm' is not a model setting"),
    ({'hparams': {'opt': {'rate': 0.1}}}, DEFAULT_CONFIG, "Expected type list for sweep grid axis 'hparams.opt.rate'"),
    (
        {'custom': [{'type': 'tmt0', 'data': {'spread': [16]}}]},
        Config(DEFAULT_CONFIG.core, DEFAULT_CONFIG.hparams, DEFAULT_CONFIG.modules),
        "type 'tmt0' is not in the base config"
    ),
], ids = ['unknown-key', 'scalar-axis', 'custom-missing'])
def test_grid_axes_rejects(grid: Any, config: Config, message: str):
    with pytest.raises(TMTError, match = message): configs.grid_axes(grid, config)

def test_grid_axes_of_an_unset_optional_setting():
    axes = configs.grid_axes({'hparams': {'opt': {'warmup': [None, 5]}}}, DEFAULT_CONFIG)
    assert axes == {('hparams', 'opt', 'warmup'): [None, 5]}

def test_default_grid_leaves_out_hparams():
    assert DEFAULT_GRID == {
        'core': {'dim': [512, 1024], 'layers': [16]},
        'modules': {'block': [['tmt0']], 'loss': ['tmt0']},
        'custom': [{'type': 'tmt0', 'data': {'spread': [32]}}],
        'seed': [11, 22]
    }

def test_create_grid_covers_configs():
    pattern = DEFAULT_CONFIG.replace('modules', block = ('tmt0', 'swa')).replace('hparams', temp = 0.5)
    spread = configs.override(DEFAULT_CONFIG, {('custom', 'tmt0', 'spread'): 8})
    bare = dataclasses.replace(DEFAULT_CONFIG, custom = ())

    grid = configs.create_grid([bare, pattern, spread, DEFAULT_CONFIG])
    assert grid == {
        'core': {'dim': [512], 'layers': [16]},
        'hparams': {'opt': {'rate': [0.0005], 'upper': [120000], 'lower': [40000]}, 'temp': [0.75, 0.5]},
        'modules': {'block': [['tmt0'], ['tmt0', 'swa']], 'loss': ['tmt0']},
        'custom': [{'type': 'tmt0', 'data': {'spread': [32, 8]}}]
    }

    # every config comes back as one of the grid's candidates
    axes = configs.grid_axes(grid, DEFAULT_CONFIG)
    candidates = [configs.override(DEFAULT_CONFIG, dict(zip(axes, values))) for values in itertools.product(*axes.values())]
    assert all(config in candidates for config in (pattern, spread, DEFAULT_CONFIG))

def test_create_grid_keeps_an_optional_setting_that_only_some_set():
    warmed = configs.override(DEFAULT_CONFIG, {('hparams', 'opt', 'warmup'): 5})
    assert configs.create_grid([warmed, DEFAULT_CONFIG])['hparams']['opt']['warmup'] == [5, None]

@pytest.mark.parametrize(('chosen', 'sections', 'message'), [
    ([], None, 'configs for a sweep grid'),
    ([DEFAULT_CONFIG], ['cores'], 'sweep grid section'),
], ids = ['no-configs', 'unknown-section'])
def test_create_grid_rejects(chosen: list[Config], sections: list[str] | None, message: str):
    with pytest.raises(TMTError, match = message): configs.create_grid(chosen, sections = sections)

def test_override_parses_and_checks():
    changed = configs.override(DEFAULT_CONFIG, {('hparams', 'temp'): 1, ('custom', 'tmt0', 'spread'): 8})
    assert type(changed.hparams.temp) is float and changed.hparams.temp == 1.0
    assert changed.custom == (TMT0Config(spread = 8), )

    with pytest.raises(TMTError, match = 'Expected positive number > 0 for config.core.dim'):
        configs.override(DEFAULT_CONFIG, {('core', 'dim'): 0})

def test_parse_overrides():
    config = helpers.MockConfig().config
    changes = configs.parse_overrides(config, ['core.dim=8', 'custom.tmt0.spread=2', 'modules.loss=ceonly', 'hparams.temp=1'])
    changed = configs.override(config, changes)

    assert (changed.core.dim, changed.custom[0].spread, changed.modules.loss, changed.hparams.temp) == (8, 2, 'ceonly', 1.0)

def test_parse_overrides_of_an_unset_optional_setting():
    changed = configs.override(DEFAULT_CONFIG, configs.parse_overrides(DEFAULT_CONFIG, ['hparams.opt.warmup=5']))
    assert changed.hparams.opt.warmup == 5

@pytest.mark.parametrize(('entry', 'message'), [
    ('core.dim', 'takes PATH=VALUE'),
    ('core.dims=8', "'core.dims' is not a model setting"),
    ('core.vocab=257', "'core.vocab' is not a model setting"),  # the tokenizer decides it
    ('custom.tmt0=8', 'names a section, not a setting'),
    ('modules.block=[tmt0]', r'takes a JSON value, such as \["tmt0"\]'),
], ids = ['no-value', 'unknown', 'vocab', 'section', 'not-json'])
def test_parse_overrides_invalid(entry: str, message: str):
    with pytest.raises(TMTError, match = message):
        configs.parse_overrides(helpers.MockConfig().config, [entry])
