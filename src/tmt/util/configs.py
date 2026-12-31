from __future__ import annotations

from tmt.util import validation
from tmt.util.base import types

from typing import Any, NamedTuple

type ConfigValue = int | float | bool | str | tuple[ConfigValue, ...]
type Config = dict[str, ConfigValue]

type GroupedConfig = dict[str, ConfigValue | dict[str, ConfigValue]]
type Grid = dict[str, list[ConfigValue]]

VERSION = 2

class Intervals(NamedTuple):
    '''Training steps between each log, save, eval and sample.'''

    log: int
    save: int
    eval: int
    sample: int

class Sampling(NamedTuple):
    '''Prompt, seed and length of the samples taken during training.'''

    prompt: str
    seed: int
    length: int

DEFAULT_CONFIG: Config = {
    'dim': 512,
    'layers': 16,
    'spread': 32,

    'block': 'tmt0',
    'loss': 'tmt0',

    'temp': 0.75,
    'lr': (40000, 120000, 0.0005)
}

DEFAULT_GRID: Grid = {
    'dim': [512, 1024],
    'layers': [16],
    'spread': [32],

    'block': ['tmt0'],
    'loss': ['tmt0'],

    'seed': [11, 22]
}

def normalize(key: str, value: Any) -> ConfigValue:
    '''JSON lists become tuples, and a whole number where the default is a float becomes a float, so "temp": 1 works.'''

    value = types.tuplify(value)

    default = DEFAULT_CONFIG.get(key)
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool): return float(value)

    return value

def group_config(config: Config) -> GroupedConfig:
    lower, upper, rate = config['lr']

    return {
        'core': {
            'modules': {
                'block': config['block'],
                'loss': config['loss']
            },
            'dimensions': {
                'dim': config['dim'],
                'layers': config['layers'],
                'spread': config['spread']
            }
        },
        'hparams': {
            'opt': {
                'lower': lower,
                'upper': upper,
                'rate': rate
            },
            'temp': config['temp']
        },
        'custom': {name: value for name, value in config.items() if name not in DEFAULT_CONFIG}
    }

def ungroup_config(config: GroupedConfig) -> Config:
    # custom is the only optional section, so any other top-level key is a typo that would be ignored
    validation.key_optional(config, ['core', 'hparams'], ['custom'], 'config')

    validation.key_difference(config['core'], ['modules', 'dimensions'], 'config.core')
    validation.key_difference(config['core']['modules'], ['block', 'loss'], 'config.core.modules')
    validation.key_difference(config['core']['dimensions'], ['dim', 'layers', 'spread'], 'config.core.dimensions')

    validation.key_difference(config['hparams'], ['opt', 'temp'], 'config.hparams')
    validation.key_difference(config['hparams']['opt'], ['lower', 'upper', 'rate'], 'config.hparams.opt')

    validation.instance(config.get('custom', {}), dict, 'config.custom')

    flattened = {}

    flattened.update(config['core']['modules'])
    flattened.update(config['core']['dimensions'])

    flattened['temp'] = config['hparams']['temp']
    flattened['lr'] = (
        config['hparams']['opt']['lower'], config['hparams']['opt']['upper'], config['hparams']['opt']['rate']
    )

    for key in config.get('custom', {}):
        validation.iterable_elements((key, ), flattened, 'Custom model config setting (should not override base config)', exclude = True)

        value = config['custom'][key]
        flattened[key] = value

    return {key: normalize(key, value) for key, value in flattened.items()}