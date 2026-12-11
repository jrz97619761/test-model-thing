from __future__ import annotations

import tmt.util.validation as validation

from typing import Any

type ConfigValue = int | float | bool | str | tuple[ConfigValue, ...]
type Config = dict[str, ConfigValue]

type GroupedConfig = dict[str, ConfigValue | dict[str, ConfigValue]]
type Grid = dict[str, list[ConfigValue]]

VERSION = 2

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

    value = validation.tuplify(value)

    default = DEFAULT_CONFIG.get(key)
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool): return float(value)

    return value

def group_config(config: Config) -> GroupedConfig:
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
                'lower': config['lr'][0],
                'upper': config['lr'][1],
                'rate': config['lr'][2]
            },
            'temp': config['temp']
        },
        'custom': {name: value for name, value in config.items() if name not in DEFAULT_CONFIG}
    }

def ungroup_config(config: GroupedConfig) -> Config:
    validation.key_difference(config, ['core', 'hparams'], 'grouped config', strict = False)

    # custom is the only optional section, so any other top-level key is a typo that would be ignored
    extra = sorted(set(config) - {'core', 'hparams', 'custom'})
    validation.require(not extra, f'mapping \'grouped config\' has extra keys: {validation.format_iterable(extra)}')

    validation.key_difference(config['core'], ['modules', 'dimensions'], 'grouped config -> core')
    validation.key_difference(config['core']['modules'], ['block', 'loss'], 'grouped config -> core -> modules')
    validation.key_difference(config['core']['dimensions'], ['dim', 'layers', 'spread'], 'grouped config -> core -> dimensions')

    validation.key_difference(config['hparams'], ['opt', 'temp'], 'grouped config -> hparams')
    validation.key_difference(config['hparams']['opt'], ['lower', 'upper', 'rate'], 'grouped config -> hparams -> opt')

    validation.instance(config.get('custom', {}), dict, 'grouped config -> custom')

    flattened = {}

    flattened.update(config['core']['modules'])
    flattened.update(config['core']['dimensions'])

    flattened['temp'] = config['hparams']['temp']
    flattened['lr'] = (
        config['hparams']['opt']['lower'], config['hparams']['opt']['upper'], config['hparams']['opt']['rate']
    )

    for key in config.get('custom', {}):
        validation.require(key not in flattened, 'custom model config attempts to override base config option')

        value = config['custom'][key]
        flattened[key] = value

    return {key: normalize(key, value) for key, value in flattened.items()}