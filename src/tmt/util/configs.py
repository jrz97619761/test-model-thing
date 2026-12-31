from __future__ import annotations

import dataclasses
import json
import math
import typing

from tmt.util import validation
from tmt.util.base import texts, errors

from typing import Any, ClassVar, Iterable, NamedTuple, Self

VERSION = '2.0'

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

# sections

type SettingPath = tuple[str, ...]

@dataclasses.dataclass(frozen = True)
class Section:
    '''A config section: a frozen dataclass of numbers, strings and nested sections, read from and written to JSON.'''

    optional: ClassVar[tuple[str, ...]] = ()

    def check(self) -> None: return None

    @classmethod
    def parse(cls, data: Any, name: str) -> Self:
        hints = typing.get_type_hints(cls)
        names = [field.name for field in dataclasses.fields(cls)]

        validation.instance(data, dict, name)
        validation.key_optional(data, [key for key in names if key not in cls.optional], cls.optional, name)

        values = {key: parse_value(hints[key], data[key], f'{name}.{key}') for key in names if key in data}
        section = cls(**values)
        section.check()

        return section

    def dump(self) -> dict[str, Any]:
        return {
            field.name: dump_value(getattr(self, field.name))
            for field in dataclasses.fields(self)
            if not (field.name in self.optional and getattr(self, field.name) is None)
        }

    @classmethod
    def default(cls, key: str | SettingPath) -> Any:
        if isinstance(key, str): key = tuple(key.split('.'))

        for field in dataclasses.fields(cls):
            if field.name != key[0]: continue
            
            if field.default is not dataclasses.MISSING:
                default = field.default
                break
            elif field.default_factory is not dataclasses.MISSING:
                default = field.default_factory()
                break

        else: raise errors.TMTError.error(
            f'Section {texts.format_type(cls)} does not include field {key[0]}!',
            hint = 'This is a TMT bug! Please open an issue and provide any details.'
        )

        if dataclasses.is_dataclass(default) and isinstance(default, Section):
            return default.default(key[1:])

        return default

def parse_value(hint: Any, value: Any, name: str) -> Any:
    if isinstance(hint, type) and issubclass(hint, Section): return hint.parse(value, name)

    # a tuple[item, ...] setting is a JSON list
    if typing.get_origin(hint) is tuple:
        validation.instance(value, list, name)
        item, _ = typing.get_args(hint)
        return tuple(parse_value(item, entry, f'{name}[{index}]') for index, entry in enumerate(value))

    if hint is float and isinstance(value, int) and not isinstance(value, bool): value = float(value)  # so "temp": 1 works

    if isinstance(value, bool) and hint is not bool: validation.require(False, f'{name} should be a number, not a boolean')
    validation.instance(value, hint, name)

    return value

def dump_value(value: Any) -> Any:
    if isinstance(value, Section): return value.dump()
    if isinstance(value, tuple): return [dump_value(item) for item in value]
    return value

@dataclasses.dataclass(frozen = True)
class Core(Section):
    dim: int = 512
    layers: int = 16
    vocab: int | None = None  # the model fills it in from its tokenizer

    optional: ClassVar[tuple[str, ...]] = ('vocab', )

    def check(self) -> None:
        for key in ('dim', 'layers'): validation.positive(getattr(self, key), f'config.core.{key}')
        if self.vocab is not None: validation.positive(self.vocab, 'config.core.vocab')

@dataclasses.dataclass(frozen = True)
class Opt(Section):
    lower: int = 40000
    upper: int = 120000
    rate: float = 0.0005
    warmup: int | None = None

    optional: ClassVar[tuple[str, ...]] = ('warmup', )

    def check(self) -> None:
        for key in (
            'rate', 'upper', 'lower', 'warmup'
        ) if self.warmup is not None else (
            'rate', 'upper', 'lower'
        ): validation.positive(getattr(self, key), f'config.hparams.opt.{key}', strict = False)

        validation.finite(self.rate, 'config.hparams.opt.rate')
        validation.require(self.upper > self.lower, 'config.hparams.opt.upper should be above config.hparams.opt.lower')

        if self.warmup is not None:
            validation.number(self.warmup, 'config.hparams.opt.warmup', floats = False)
            validation.bounded(self.warmup, 'lt', self.upper, 'config.hparams.opt.warmup')

@dataclasses.dataclass(frozen = True)
class Hparams(Section):
    opt: Opt = Opt()
    temp: float = 0.75

    def check(self) -> None:
        validation.positive(self.temp, 'config.hparams.temp', strict = False)
        validation.finite(self.temp, 'config.hparams.temp')

@dataclasses.dataclass(frozen = True)
class Modules(Section):
    block: tuple[str, ...] = ('tmt0', )  # a pattern of blocks, repeated to fill core.layers
    loss: str = 'tmt0'

    def check(self) -> None: validation.require(self.block, 'config.modules.block should name at least one block')

# custom

@dataclasses.dataclass(frozen = True)
class CustomConfig(Section):
    '''Base for a custom config format. `type` names the format, not a block: blocks that read the same settings share one.'''

    type: ClassVar[str]

@dataclasses.dataclass(frozen = True)
class TMT0Config(CustomConfig):
    type: ClassVar[str] = 'tmt0'

    spread: int = 32

    def check(self) -> None: validation.positive(self.spread, 'config.custom.tmt0.spread')

CUSTOM: dict[str, type[CustomConfig]] = {cls.type: cls for cls in (TMT0Config, )}

def parse_custom(data: Any) -> tuple[CustomConfig, ...]:
    validation.instance(data, list, 'config.custom')

    entries = []
    for index, entry in enumerate(data):
        name = f'config.custom[{index}]'

        validation.instance(entry, dict, name)
        validation.key_difference(entry, ['type', 'data'], name)
        validation.instance(entry['type'], str, f'{name}.type')
        validation.require(entry['type'] in CUSTOM, f'{name}.type {texts.escape(repr(entry['type']))} is not a known custom format, known: {', '.join(sorted(CUSTOM))}')

        entries.append(CUSTOM[entry['type']].parse(entry['data'], f'config.custom.{entry['type']}'))

    types = [entry.type for entry in entries]
    validation.require(len(set(types)) == len(types), 'config.custom should hold each type at most once')

    return tuple(entries)

# config

@dataclasses.dataclass(frozen = True)
class Config(Section):
    core: Core
    hparams: Hparams
    modules: Modules
    custom: tuple[CustomConfig, ...] = ()

    optional: ClassVar[tuple[str, ...]] = ('custom', )

    @classmethod
    def parse(cls, data: Any, name: str = 'config') -> Config:
        validation.instance(data, dict, name)
        validation.key_optional(data, ['core', 'hparams', 'modules'], ['custom'], name)

        config = cls(
            Core.parse(data['core'], f'{name}.core'),
            Hparams.parse(data['hparams'], f'{name}.hparams'),
            Modules.parse(data['modules'], f'{name}.modules'),
            parse_custom(data.get('custom', []))
        )
        config.check()

        return config

    def check(self) -> None:
        '''Checks every section, and how they fit together. parse checks the sections already, but a config built in code skips parse.'''

        validation.instance(self.modules.block, tuple, 'config.modules.block')
        for section in (self.core, self.hparams.opt, self.hparams, self.modules, *self.custom): section.check()

        layers, pattern = self.core.layers, len(self.modules.block)
        validation.require(
            layers % pattern == 0,
            f'config.core.layers ({layers}) should be a multiple of the length of config.modules.block ({pattern})'
        )

    @property
    def stack(self) -> tuple[str, ...]:
        '''The block for each layer: config.modules.block repeated to fill config.core.layers.'''

        return self.modules.block * (self.core.layers // len(self.modules.block))

    def dump(self) -> dict[str, Any]:
        return {**super().dump(), 'custom': [{'type': entry.type, 'data': entry.dump()} for entry in self.custom]}

    def find(self, cls: type[CustomConfig]) -> CustomConfig | None:
        return next((entry for entry in self.custom if entry.type == cls.type), None)

    def read(self, cls: type[CustomConfig] | None, name: str) -> CustomConfig | None:
        '''The custom entry a block or loss called `name` reads, or None if it reads none (cls is None). A missing entry is an error.'''

        if cls is None: return None

        custom = self.find(cls)
        validation.require(custom is not None, f'{name} needs a config.custom entry of type {cls.type!r}')

        return custom

    def replace(self, section: str, **changes: Any) -> Config:
        return dataclasses.replace(self, **{section: dataclasses.replace(getattr(self, section), **changes)})

DEFAULT_CONFIG = Config(Core(), Hparams(), Modules(), (TMT0Config(), ))

def all_settings(config: Config) -> dict[str, Any]:
    '''Every setting that --set and sweep grids can change, by section, with None for an optional one that is unset.'''
    def walk(section: Section) -> dict[str, Any]:
        values = {field.name: getattr(section, field.name) for field in dataclasses.fields(section)}
        return {name: walk(value) if isinstance(value, Section) else dump_value(value) for name, value in values.items()}

    settings = {name: walk(getattr(config, name)) for name in ('core', 'hparams', 'modules')}
    settings['custom'] = {entry.type: walk(entry) for entry in config.custom}

    if config.core.vocab is None: del settings['core']['vocab']  # the tokenizer decides it
    return settings

# grid

type GridAxis = list[Any]
type GridAxes = dict[SettingPath, GridAxis]

type Grid = dict[str, Any]

def grid_axis(path: SettingPath, values: Any, setting: Any = None) -> GridAxis:
    name = '.'.join(path)

    validation.instance(values, list, f'sweep grid axis {name!r}')
    validation.require(values, f'sweep grid axis {name!r} must be nonempty')

    # a list setting such as modules.block sweeps whole lists: [['tmt0'], ['tmt0', 'swa']]
    if isinstance(setting, list):
        validation.require(
            all(isinstance(item, list) for item in values),
            f'sweep grid axis {name!r} should hold lists, one per candidate, such as [{setting!r}]'
        )

    return values

def grid_section(node: Any, settings: dict[str, Any], path: SettingPath) -> GridAxes:
    validation.instance(node, dict, f'sweep grid section {'.'.join(path)!r}')
    axes: GridAxes = {}

    for key, value in node.items():
        validation.instance(key, str, 'sweep grid key')
        subpath = (*path, key)

        # a misspelled key would otherwise sweep nothing, and every candidate would match
        validation.require(key in settings, f'sweep grid key {texts.escape(repr('.'.join(subpath)))} is not a model setting')

        if isinstance(settings[key], dict): axes.update(grid_section(value, settings[key], subpath))
        else: axes[subpath] = grid_axis(subpath, value, settings[key])

    return axes

def grid_custom(entries: Any, config: Config) -> GridAxes:
    validation.instance(entries, list, 'sweep grid custom')

    settings = all_settings(config)['custom']
    axes: GridAxes = {}

    for index, entry in enumerate(entries):
        name = f'sweep grid custom[{index}]'

        validation.instance(entry, dict, name)
        validation.key_difference(entry, ['type', 'data'], name)
        validation.instance(entry['type'], str, f'{name}.type')
        validation.require(
            entry['type'] in settings,
            f'{name} type {texts.escape(repr(entry['type']))} is not in the base config; add it to the base config\'s custom list first'
        )

        axes.update(grid_section(entry['data'], settings[entry['type']], ('custom', entry['type'])))

    return axes

def grid_axes(grid: Any, config: Config) -> GridAxes:
    '''The grid's axes by path. A grid has model.json's shape with a list of values at each swept setting, and a top-level seed list.'''

    validation.instance(grid, dict, 'sweep grid')

    settings = all_settings(config)
    axes: GridAxes = {}

    for key, value in grid.items():
        validation.instance(key, str, 'sweep grid key')

        if key == 'seed': axes[('seed', )] = grid_axis(('seed', ), value)
        elif key == 'custom': axes.update(grid_custom(value, config))
        else:
            validation.require(key in settings, f'sweep grid key {texts.escape(repr(key))} is not a model setting')
            axes.update(grid_section(value, settings[key], (key, )))

    return axes

def merge_settings(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    '''One tree of settings with, at each setting, the list of distinct values the given trees hold. One that is unset
    in all of them is left out.'''

    merged = {}
    for key in dict.fromkeys(key for node in nodes for key in node):
        values = [node[key] for node in nodes if key in node]

        if isinstance(values[0], dict): merged[key] = merge_settings(values)
        elif any(value is not None for value in values):
            merged[key] = [value for index, value in enumerate(values) if value not in values[:index]]

    return merged

def create_grid(configs: Iterable[Config], seeds: Iterable[int] = (), sections: Iterable[str] | None = None) -> Grid:
    '''The sweep grid that covers the given configs: each setting lists every value it takes in them.

    A sweep runs all combinations, so configs that differ in several settings give more candidates than configs.
    `sections` limits the grid to those sections, and leaves the rest to the sweep's model.json.'''

    configs = list(configs)
    validation.iterable_nonempty(configs, 'configs for a sweep grid')

    grid = merge_settings([all_settings(config) for config in configs])

    if sections is not None:
        sections = list(sections)
        validation.iterable_elements(sections, grid, 'sweep grid section')
        grid = {key: grid[key] for key in sections}

    if 'custom' in grid: grid['custom'] = [{'type': name, 'data': data} for name, data in grid['custom'].items()]
    if seeds := list(seeds): grid['seed'] = seeds

    return grid

# hparams are left out, so a sweep takes them from model.json
DEFAULT_GRID = create_grid(
    (DEFAULT_CONFIG, DEFAULT_CONFIG.replace('core', dim = 1024)),
    seeds = (11, 22), sections = ('core', 'modules', 'custom')
)

def parse_overrides(config: Config, entries: Iterable[str]) -> dict[SettingPath, Any]:
    '''PATH=VALUE settings as changes for override. A value is JSON, or else a string.'''

    settings = all_settings(config)
    changes = {}

    for entry in entries:
        name, found, text = entry.partition('=')
        validation.require(found, f'--set takes PATH=VALUE, such as core.dim=64, not {texts.escape(repr(entry))}')

        path = tuple(name.split('.'))
        node = settings
        for key in path:
            validation.require(isinstance(node, dict) and key in node, f'--set {texts.escape(repr(name))} is not a model setting')
            node = node[key]

        validation.require(not isinstance(node, dict), f'--set {texts.escape(repr(name))} names a section, not a setting')

        try: changes[path] = json.loads(text)
        except ValueError:
            validation.require(not isinstance(node, list), lambda: texts.escape(
                f'--set {name} takes a JSON value, such as {json.dumps(node)}, not {text!r}'
            ))
            changes[path] = text

    return changes

def override(config: Config, changes: dict[SettingPath, Any]) -> Config:
    '''The config with each path set to its value, parsed and checked as model.json would be.'''

    data = config.dump()

    for path, value in changes.items():
        if path[0] == 'custom':
            node = next(entry['data'] for entry in data['custom'] if entry['type'] == path[1])
            path = path[2:]
        else: node = data

        for key in path[:-1]: node = node[key]
        node[path[-1]] = value

    return Config.parse(data)

def flatten_settings(model: dict[str, Any]) -> dict[str, Any]:
    '''A config as dotted paths, the names --set and sweep grids use.'''
    flat = {}

    def walk(node: dict[str, Any], path: str) -> None:
        for key, value in node.items():
            if isinstance(value, dict): walk(value, f'{path}{key}.')
            else: flat[path + key] = value

    walk({key: value for key, value in model.items() if key != 'custom'}, '')
    for entry in model.get('custom', []): walk(entry['data'], f'custom.{entry['type']}.')

    return flat

def grid_size(grid: Grid) -> int:
    def size(node: Any) -> int: return math.prod(map(size, node.values())) if isinstance(node, dict) else len(node)

    return size({key: value for key, value in grid.items() if key != 'custom'}) * math.prod(
        size(entry['data']) for entry in grid.get('custom', [])
    )
