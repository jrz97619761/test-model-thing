from __future__ import annotations

from typing import Iterable, Any, TYPE_CHECKING
from collections.abc import Callable

from rich import markup

from tmt.util.base import types

if TYPE_CHECKING: from mlx.core import Dtype

# utilities

WRAPS: dict[str, tuple[str, str]] = {
    'quote': ('\'', '\''),
    'paren': ('(', ')'),
    'curly': ('{', '}'),
    'angle': ('<', '>'),
    'pipe': ('|', '|'),
}

def wrap(text: str, type: str = 'quote') -> str:
    split = type.split(maxsplit = 1)
    if len(split) < 1: return text

    if split[0] in WRAPS: begin, end = WRAPS[split[0]]
    else: begin, end = f'[{split[0]}]', f'[/{split[0]}]'

    return f'{begin}{
        text if len(split) == 1 else wrap(text, split[1])
    }{end}'

def escape(value: Any) -> str:
    '''Makes a value print as written, rather than be read as Rich markup. Use it on anything a user can type.'''
    text = str(value)
    body = text.rstrip('\\')

    # rich only handles one trailing backslash, so the trailing ones are doubled here
    return markup.escape(body) + '\\' * 2 * (len(text) - len(body))

def ordered(items: Iterable[Any]) -> list[Any]:
    '''sorted(), or repr order when the items cannot be compared with each other.'''
    items = list(items)

    try: return sorted(items)
    except TypeError: return sorted(items, key = repr)

def format_iter(iter: Iterable[str], newln = False, quote = '\'', sep = ',') -> str:
    return f'{quote}{f'{quote}{sep}{'\n\n' if newln else ' '}{quote}'.join(str(e) for e in iter)}{quote}'

def format_type(tp) -> str:
    return str(tp).replace('|', 'or').replace('<class \'', '').replace('\'>', '')

def format_dtype(dtype: Dtype):
    return str(dtype).split('.')[-1]

def strip_markup(text: str) -> str:
    from rich.text import Text
    return Text.from_markup(text).plain

def strip_ansi(text: str) -> str:
    from rich.text import Text
    return Text.from_ansi(text).plain

def printable(text: str, keep: str = '\n\t') -> str:
    '''Escapes control characters, which a terminal would act on, apart from the kept ones.'''
    return ''.join(c if c.isprintable() or c in keep else c.encode('unicode_escape').decode() for c in text)

def one_line(text: str) -> str: return printable(text, keep = '')

def counted(number: int, noun: str) -> str: return f'{number} {noun}{'' if number == 1 else 's'}'

def unwrap(text: str) -> str:
    '''Removes all whitespace characters, excluding space, from string.'''
    import re
    return re.sub(r' +', ' ', ''.join(re.split(r'[^\S ]+', text)))

# all tmt error/warn/info strings go here

type Template[*Ts] = Callable[[*Ts], str]

VAL_TRYCATCH: Template[Exception, str] = lambda e, msg: (
    f'Caught an exception of type {wrap(format_type(type(e)), 'bold cyan')}:'
    f' {msg}'
)

VAL_EXPECT: Template[str, str, str, str, str] = lambda name, current_tp, current, expected_tp, expected: (
    f'Expected {expected_tp} {wrap(escape(expected), 'bold cyan')}'
    f' for {wrap(escape(name), 'bold underline')},'
    f' instead of {current_tp} {wrap(escape(current), 'bold red')}'
)

VAL_RECEIVE: Template[str, str] = lambda name, text: (
    f'Received {name}:'
    f' {wrap(escape(text), 'bold red')}'
)

VAL_INSTANCE: Template[str, Any, Any] = lambda name, received, expected: VAL_EXPECT(
    name, 'type', format_type(received), 'type', format_type(expected)
)

VAL_EQUALITY: Template[str, Any, Any, bool] = lambda name, a, b, invert: VAL_EXPECT(
    name,
    'equal objects' if invert else 'unequal objects', f'{str(a)} {'==' if invert else '!='} {str(b)}',
    'unequal objects' if invert else 'equal objects', f'a != b' if invert else 'a == b'
)

VAL_NUMBER_BOUNDED: Template[str, int | float, str] = lambda name, number, cond: VAL_EXPECT(
    name, 'invalid number', str(number), f'number within bounds', cond
)

VAL_NUMBER_POSITIVE: Template[str, int | float, bool] = lambda name, number, strict: VAL_EXPECT(
    name, f'{'nonpositive' if strict else 'negative'} number', str(number),
    f'{'positive' if strict else 'nonnegative'} number', '> 0' if strict else '>= 0'
)

VAL_NUMBER_FINITE: Template[str, int | float] = lambda name, number: VAL_EXPECT(
    name, 'non-finite number', str(number), 'finite number', '(neither infinity nor NaN)'
)

VAL_NUMBER_SEED: Template[str, int] = lambda name, seed: VAL_EXPECT(
    name, 'invalid seed', str(seed), 'valid seed', f'>= 0, <= {2 ** 64 - 1} (aka 2 ^ 64 - 1)'
)

VAL_ITER_NONEMPTY: Template[str, int, bool] = lambda name, invert: VAL_EXPECT(
    name, 'array which is', 'nonempty' if invert else 'empty', 'array which is', 'empty' if invert else 'nonempty'
)

VAL_ITER_LENGTH: Template[str, int, int] = lambda name, received, expected: VAL_EXPECT(
    name, 'non-matching length', str(received), 'matching length', str(expected)
)

VAL_ITER_ELEMENT: Template[str, Any, list[Any], bool] = lambda name, received, expected, inverse: VAL_EXPECT(
    name,
    f'{'disallowed' if inverse else 'unknown'} value', str(received),
    f'valid values {'other than' if inverse else 'in'}', format_iter(ordered(expected))
)

VAL_DICT_KEY: Template[str, str, Iterable[str]] = lambda name, received, expected: VAL_EXPECT(
    name, 'unknown key', wrap(received), 'valid keys in', format_iter(ordered(expected))
)

VAL_DICT_DIFF_MISSING: Template[str, Iterable[str], Iterable[str]] = lambda name, missing, expected: VAL_EXPECT(
    name, 'having missing keys', format_iter(ordered(missing)), 'all keys in', format_iter(ordered(expected))
)

VAL_DICT_DIFF_EXTRA: Template[str, Iterable[str], Iterable[str]] = lambda name, extra, expected: VAL_EXPECT(
    name, 'having extra keys', format_iter(ordered(extra)), 'all keys in', format_iter(ordered(expected))
)

VAL_DICT_DIFF_BANNED: Template[str, Iterable[str], Iterable[str]] = lambda name, banned, expected: VAL_EXPECT(
    name, 'having banned keys', format_iter(ordered(banned)), 'all keys in', format_iter(ordered(expected))
)

VAL_ARR_SHAPE: Template[str, types.ArrayShape, types.ArrayShape] = lambda name, received, expected: VAL_EXPECT(
    name, 'shape', str(received), 'array of shape', str(expected)
)

VAL_ARR_DTYPE: Template[str, Dtype, Dtype] = lambda name, received, expected: VAL_EXPECT(
    name, 'dtype', format_dtype(received), 'array of dtype', format_dtype(expected)
)

VAL_STR_FILENAME: Template[str, str] = lambda file, why = '': VAL_RECEIVE('invalid filename', one_line(file)) + (f' ({why})' if why else '')
VAL_STR_PUBLICVAR: Template[str] = lambda value, name: VAL_RECEIVE(f'non-public variable name for {wrap(escape(name), 'bold underline')}', value)

VAL_PATH_NOTEXISTS: Template[str] = lambda path: VAL_RECEIVE('existing path', path)
VAL_PATH_EXISTS: Template[str] = lambda path: VAL_RECEIVE('nonexistent path', path)

VAL_PATH_NOTFILE: Template[str] = lambda path: VAL_RECEIVE('non-file path', path)

VAL_PATH_PARENT: Template[str] = lambda path: VAL_RECEIVE('path with invalid parent directory', path)
VAL_PATH_UNWRITABLE: Template[str] = lambda path: VAL_RECEIVE('unwritable output directory', path)
VAL_PATH_OUTPUT: Template[str] = lambda path: VAL_RECEIVE('identical source and output paths', f'{path}, {path}')

VAL_PATH_CHECKPOINT: Template[str, str] = lambda path, belongs: f'{escape(path)} is a checkpoint, where {belongs} belongs'

VAL_GLOB_NONE: Template[str, str] = lambda name, glob: VAL_RECEIVE(
    f'glob {wrap(escape(name), 'bold underline')} with no matching files', glob
)

VAL_GLOB_EMPTY: Template[str, str] = lambda name, glob: VAL_RECEIVE(
    f'glob {wrap(escape(name), 'bold underline')} with only empty files', glob
)

FILES_INVALID_UTF8: Template[str] = lambda name: VAL_RECEIVE(
    'invalid UTF8 text', name
)

FILES_INVALID_JSON: Template[str] = lambda name: VAL_RECEIVE(
    'invalid JSON data', name
)

CONFIG_BOUNDS: Template[()] = lambda: 'config.hparams.opt.upper should be above config.hparams.opt.lower'

CONFIG_LAYERS: Template[int, int] = lambda layers, pattern: (
    f'config.core.layers ({layers}) should be a multiple of the length of config.modules.block ({pattern})'
)

CONFIG_CUSTOM_UNKNOWN: Template[str, str, Iterable[str]] = lambda name, received, known: (
    f'{name} {escape(repr(received))} is not a known custom format, known: {', '.join(sorted(known))}'
)

CONFIG_CUSTOM_DUPLICATE: Template[()] = lambda: 'config.custom should hold each type at most once'
CONFIG_CUSTOM_MISSING: Template[str, str] = lambda name, format: f'{name} needs a config.custom entry of type {format!r}'

CONFIG_VOCAB: Template[int, int] = lambda vocab, size: f'config.core.vocab is {vocab}, but the tokenizer has {size} tokens'

CONFIG_SETTING_UNKNOWN: Template[str, str] = lambda source, setting: f'{source} {escape(repr(setting))} is not a model setting'
CONFIG_GRID_CUSTOM: Template[str, str] = lambda name, received: (
    f'{name} type {escape(repr(received))} is not in the base config; add it to the base config\'s custom list first'
)

CONFIG_SET_FORM: Template[str] = lambda entry: f'--set takes PATH=VALUE, such as core.dim=64, not {escape(repr(entry))}'
CONFIG_SET_SECTION: Template[str] = lambda name: f'--set {escape(repr(name))} names a section, not a setting'
CONFIG_SET_JSON: Template[str, str, str] = lambda name, example, text: escape(f'--set {name} takes a JSON value, such as {example}, not {text!r}')

CONFIG_GRID_LISTS: Template[str, Any] = lambda name, setting: (
    f'sweep grid axis {name!r} should hold lists, one per candidate, such as [{setting!r}]'
)

TIKTOKEN_INVALID: Template[()] = lambda: 'Invalid tiktoken rank file'

COLA_COLUMNS: Template[int, int] = lambda row, count: (
    f'CoLA row {row} should have 4 tab-separated columns (source, label, original label, sentence), not {count}'
)
COLA_LABEL: Template[str] = lambda label: f'CoLA row label \'{escape(label)}\' could not be converted to integer'

CHECKPOINT_HEADER: Template[()] = lambda: 'Failed to decode checkpoint header'
CHECKPOINT_JSON: Template[()] = lambda: 'Checkpoint config is invalid JSON'
CHECKPOINT_CONFIG: Template[()] = lambda: 'saved config does not match the model\'s config'
CHECKPOINT_INVALID: Template[()] = lambda: 'invalid checkpoint'
CHECKPOINT_NO_TENSORS: Template[()] = lambda: 'Checkpoint has no valid tensors'
RUN_NO_EVAL_TARGETS: Template[str, int] = lambda pattern, budget: (
    f'Eval glob {escape(repr(pattern))} has no next-token target within the byte budget {budget} after tokenization'
)

RUN_NO_TARGETS: Template[()] = lambda: 'Failed to locate valid training targets'

SWEEP_OUTPUT: Template[str] = lambda path: (
    f'Sweep output \'{escape(path)}\' is not an empty folder, choose a different one or --resume it'
)

SWEEP_OLD: Template[str] = lambda path: f'The sweep in {escape(path)} was made by an older tmt and cannot be resumed'
SWEEP_DAMAGED: Template[str] = lambda path: f'results.jsonl in {escape(path)} has rows that are not sweep results'

SWEEP_DIFFERS: Template[str, list[str]] = lambda path, differing: (
    f'--resume needs the settings of the sweep in {escape(path)}, but these differ: {escape(', '.join(differing))}'
)

SWEEP_PREFLIGHT: Template[int, int, str] = lambda failed, count, listed: escape(
    f'Sweep preflight failed for {failed} of {count} candidates, nothing was trained:{listed}'
)

RUN_KEEP_BEST: Template[str] = lambda path: (
    f'--keep-best would replace {escape(path)}, which is not a best this run saved. Move that file or pass --no-keep-best'
)

OUTPUT_IS_DATA: Template[str] = lambda path: f'OUTPUT {escape(path)} is a data file, which would be overwritten'
OUTPUT_SAME_BYTES: Template[str] = lambda path: (
    f'OUTPUT {escape(path)} holds the same bytes as a data file of the checkpoint, so it is left as it is'
)

NO_ANSWER: Template[str, str] = lambda action, path: f'No input to answer \'{action} {escape(path)}?\', so it was left as is'
