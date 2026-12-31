from __future__ import annotations

from typing import Any, Generator, Literal, TYPE_CHECKING, cast
from collections.abc import Mapping, Iterable, Callable

import math
import os

from pathlib import Path
from contextlib import contextmanager

from tmt.util.base import types, errors, texts

if TYPE_CHECKING: import mlx.core as mx

# a message that costs something to build is passed as a function, so a passing check never pays for it
type Message = str | Callable[[], str]

# control flow

def require(cond: Any, msg: Message, hint: str | None = None) -> None:
    if not cond: raise errors.TMTError.error(msg() if callable(msg) else msg, hint = hint)

@contextmanager
def trycatch(errs: type | tuple[type, ...], msg: str, trace: bool = False) -> Generator[None, None, None]:
    try: yield

    except errs as e:
        raise errors.TMTError.error(texts.VAL_TRYCATCH(e, msg)) from (e if trace else None)
    
@contextmanager
def from_file(path: types.FilePath) -> Generator[None, None, None]:
    '''Turns a failed check on a file's contents into a short error that names the file.'''
    try: yield

    except errors.TMTError as e:
        message = e.format_message()
        if str(path) not in message: message = f'{message} (in {texts.escape(path)})'
        raise errors.TMTError.error(message) from None

def expectall(fns: list[Callable[..., None]], msg: str = '', or_gate: bool = False, mute: bool = False, show_trace: bool = True) -> None:
    '''When ```or_gate``` is false (default), expect all sub-conditions to be true (and gate). Otherwise expect any sub-condition to be true (or gate). Wrap all sub-validations with lambda.'''

    caught = []
    trace = []

    for fn in fns:
        try: fn()
        except errors.TMTError as e:
            caught.append(e.format_message())
            if e.__cause__ is not None: trace.append(e.__cause__)

    if or_gate: minerrs = len(fns)
    else: minerrs = 1 # and gate

    if len(caught) < minerrs: return
    raise errors.TMTError.error(texts.VAL_EXPECTALL(caught, msg, or_gate, mute)) from ((ExceptionGroup('Nested traceback', trace) if len(trace) > 1 else trace[0]) if ((trace and not mute) and show_trace) else None)

# basic comparisons

def instance(obj: Any, tp: Any, name: str) -> None:
    tp = types.convert(tp)
    require(isinstance(obj, tp), lambda: texts.VAL_INSTANCE(name, types.convert(type(obj)), tp))

def none(value: Any, name: str, invert: bool = False) -> None:
    require((value is not None) if invert else (value is None), lambda: texts.VAL_NONE(name, value, invert))

def equality(a: Any, b: Any, name: str, invert: bool = False) -> None:
    if a is None: return none(b, name, invert)
    if b is None: return none(a, name, invert)

    require((a != b) if invert else (a == b), lambda: texts.VAL_EQUALITY(name, a, b, invert))

# numbers

def number(value: Any, name: str = 'Number', floats: bool = True) -> None:
    tp = (int | float) if floats else (int)

    # checked in one go rather than through instance(), which converts the type hint on every call
    require(isinstance(value, tp) and not isinstance(value, bool), lambda: texts.VAL_INSTANCE(name, type(value), tp))

def finite(value: Any, name: str = 'Number') -> None:
    number(value, name)
    require(math.isfinite(value), lambda: texts.VAL_NUMBER_FINITE(name, value))

def bounded(
    value: Any, mode: Literal['ge', 'le', 'gt', 'lt', 'eq', 'ne'], comp: Any,
    name: str = 'Number', err: Message | None = None
) -> None:
    number(value, name)
    number(comp, 'Bound')

    cond: bool
    s: str

    match mode:
        case 'ge': cond, s = value >= comp, f'>= {comp}'
        case 'le': cond, s = value <= comp, f'<= {comp}'
        case 'gt': cond, s = value > comp, f'> {comp}'
        case 'lt': cond, s = value < comp, f'< {comp}'
        case 'eq': cond, s = value == comp, f'== {comp}'
        case 'ne': cond, s = value != comp, f'!= {comp}'
        case _: cond, s = False, 'Invalid'

    require(cond, err if err is not None else lambda: texts.VAL_NUMBER_BOUNDED(name, value, s))

def positive(value: Any, name: str = 'Number', strict = True) -> None:
    bounded(
        value, 'gt' if strict else 'ge', 0,
        name, lambda: texts.VAL_NUMBER_POSITIVE(name, value, strict)
    )

def seed(value: Any, name: str = 'Seed') -> None:
    number(value, name, floats = False)
    bounded(value, 'ge', 0, name, lambda: texts.VAL_NUMBER_SEED(name, value))
    bounded(value, 'lt', 2 ** 64, name, lambda: texts.VAL_NUMBER_SEED(name, value))

# lists and dicts

def mapping(value: Any, name: str = 'Mapping') -> None:
    instance(value, Mapping, name)

def iterable(value: Any, name: str = 'Iterable') -> None:
    instance(value, Iterable, name)

def iterable_nonempty(value: Any, name: str = 'Iterable', invert: bool = False) -> None:
    iterable(value)
    require((not value) if invert else value, lambda: texts.VAL_ITER_NONEMPTY(name, invert))

def iterable_length(actual: Any, expected: Any, name: str = 'Iterable') -> None:
    iterable(actual)
    iterable(expected)

    require(len(actual) == len(expected), lambda: texts.VAL_ITER_LENGTH(name, len(actual), len(expected)))

def iterable_elements(elements: Any, iter: Any, name: str = 'Element', exclude: bool = False) -> None:
    iterable(elements)
    expectall([
        lambda e = element: require(
            (e not in iter) if exclude else (e in iter),
            lambda: texts.VAL_ITER_ELEMENT(name, e, elements if exclude else iter, exclude)
        ) for element in elements
    ])

def set_comparison(
    a: Any, mode: Literal['eq', 'ne', 'sub', 'psub', 'sup', 'psup', 'dj'], b: Any,
    name: str = 'Set', err: Message | None = None
) -> None:
    instance(a, set, name)
    instance(b, set, name)

    _a: set = a
    _b: set = b

    cond: bool
    s: str

    match mode:
        case 'eq': cond, s = a == b, f'a == b'
        case 'ne': cond, s = a != b, f'a != b'
        case 'sub': cond, s = a <= b, f'a <= b'
        case 'psub': cond, s = a < b, f'a < b'
        case 'sup': cond, s = a >= b, f'a >= b'
        case 'psup': cond, s = a > b, f'a > b'
        case 'dj': cond, s = _a.isdisjoint(_b), f'a disjoint to b'
        case _: cond, s = False, 'Invalid'

    require(cond, err if err is not None else lambda: texts.VAL_SET_COMPARISON(name, a, b, s))

def key_exists(key: Any, map: Any, name: str = 'Key') -> None:
    mapping(map)
    instance(key, str, name)

    require(key in map, lambda: texts.VAL_DICT_KEY(name, key, map))

def member(map: Any, key: str, tp: Any, name: str) -> Any:
    '''The value at a key of a record, which has to be there with the given type. `name` is its full name.'''
    value = map.get(key)
    instance(value, tp, name)

    return value

def key_difference(actual: Any, expected: Any, name: str, missing = True, extra = True, banned: Any = []) -> None:
    mapping(actual)
    iterable(expected)
    iterable(banned)

    if missing:
        absent = texts.ordered(set(expected) - set(actual))
        require(not absent, lambda: texts.VAL_DICT_DIFF_MISSING(name, absent, expected))

    if banned:
        found = set(actual) & set(banned)
        require(not found, lambda: texts.VAL_DICT_DIFF_BANNED(name, found, expected))

    if extra:
        unknown = texts.ordered(set(actual) - set(expected))
        require(not unknown, lambda: texts.VAL_DICT_DIFF_EXTRA(name, unknown, expected))

def key_optional(actual: Any, required: Any, optional: Any, name: str, banned: Any = []) -> None:
    key_difference(actual, required, name, extra = False, banned = banned)
    key_difference(actual, [*required, *optional], name, missing = False)

# mlx arrays

def array(arr: Any, name: str = 'Array') -> None:
    import mlx.core as mx
    instance(arr, mx.array, name)

def array_shape(arr: Any, shape: types.ArrayShape, dtype: mx.Dtype, name: str = 'Array') -> None:
    array(arr)
    a: mx.array = arr

    # blocks check their fields on every step, so the itemised checks below only run to explain a mismatch
    if a.dtype == dtype and len(a.shape) == len(shape) and all(e is None or s == e for s, e in zip(a.shape, shape)): return

    expectall([
        lambda: iterable_length(a.shape, shape, name),
        lambda: equality(a.dtype, dtype, f'{name} Dtype'),
        lambda: expectall([
            lambda: expectall([
                lambda e = expected: none(e, f'{name} shape parameter'),
                lambda a = actual, e = expected: equality(a, e, f'{name} shape parameter')
            ], or_gate = True) for actual, expected in zip(a.shape, shape)
        ])
    ], msg = texts.VAL_ARR_SHAPE(name, a.shape, shape, a.dtype, dtype))

def array_match(arr: Any, expected: Any, name: str) -> None:
    array(expected)
    e: mx.array = expected
    
    array_shape(arr, e.shape, e.dtype, name)

def arrays_match(actual: Any, expected: Any, name: str) -> None:
    mapping(actual)
    mapping(expected)

    key_difference(actual, expected, name)
    expectall([
        lambda k = key: array_match(actual[k], expected[k], f'{name} (\'{k}\')')
        for key in expected
    ])

# strings

def string(value: Any, name: str = 'String') -> None:
    instance(value, str, name)

# leaves room under the usual 255-byte limit for what tmt adds to a name, such as .best.safetensors
FILENAME_BYTES = 200

def string_filename(filename: Any, name: str = 'Filename') -> None:
    import unicodedata

    string(filename, name)
    expectall([
        lambda: iterable_nonempty(filename, name),
        lambda: iterable_elements((filename, ), ('.', '..'), name, exclude = True),
        lambda: iterable_elements(('/', '\\', '\0'), filename, f'{name} Character', exclude = True),
        # control characters and line breaks, which would split the rows of a listing
        lambda: require(
            not any(unicodedata.category(c) in ('Cc', 'Zl', 'Zp') for c in filename), f'{name} should not hold control characters'
        ),
        lambda: bounded(len(filename.encode(errors = 'surrogateescape')), 'le', FILENAME_BYTES, f'{name} length in bytes')
    ], msg = texts.VAL_STR_FILENAME(filename))

def string_publicvar(value: Any, name: str = 'Name') -> None:
    string(value, name)
    val: str = value

    require(not val.startswith('_'), lambda: texts.VAL_STR_PUBLICVAR(value, name))

# paths

def path(value: Any, name: str = 'Path') -> None:
    instance(value, types.FilePath, name)

def path_notexists(p: Any) -> None:
    path(p)
    require(not Path(p).exists(), lambda: texts.VAL_PATH_NOTEXISTS(p))

def path_exists(p: Any) -> None:
    path(p)
    require(Path(p).exists(), lambda: texts.VAL_PATH_EXISTS(p))

def path_file(p: Any) -> None:
    path_exists(p)
    require(Path(p).is_file(), lambda: texts.VAL_PATH_NOTFILE(p))

def path_dir(p: Any) -> None:
    path_exists(p)
    require(Path(p).is_dir(), lambda: texts.VAL_PATH_NOTDIR(p))

def path_nonempty(p: Any) -> None:
    path_dir(p)
    require(any(Path(p).iterdir()), lambda: texts.VAL_PATH_NONEMPTY(p))

def path_empty(p: Any) -> None:
    path_dir(p)
    require(not any(Path(p).iterdir()), lambda: texts.VAL_PATH_EMPTY(p))

def path_parent(p: Any) -> None:
    path(p)
    require(Path(p).parent.is_dir(), lambda: texts.VAL_PATH_PARENT(p))

def path_writable(p: Any) -> None:
    '''The folder a file would be written in exists and can be written to.'''
    path_parent(p)
    folder = Path(p).resolve().parent  # a symlinked output is written where it points
    require(os.access(folder, os.W_OK), lambda: texts.VAL_PATH_UNWRITABLE(folder))

def not_checkpoint(p: Any, belongs: str) -> None:
    '''Refuses a checkpoint given where a JSON file belongs, before it is read as one.'''
    path(p)
    require(Path(p).suffix != '.safetensors', lambda: f'{texts.escape(p)} is a checkpoint, where {belongs} belongs')

def path_output(out: Any, src: Any) -> None:
    path_writable(out)
    path(src)
    
    output = Path(out)
    require(not (output.exists() and output.samefile(src)), lambda: texts.VAL_PATH_OUTPUT(str(out)))

def globs(**patterns: str) -> None:
    import glob

    for role, pattern in patterns.items():
        matched = [path for path in glob.iglob(pattern, recursive = True) if os.path.isfile(path)]

        hint = 'Add text files that match it, or give another glob (--help lists the option)'
        require(matched, lambda: texts.VAL_GLOB_NONE(role, pattern), hint)
        require(any(os.path.getsize(path) for path in matched), lambda: texts.VAL_GLOB_EMPTY(role, pattern), hint)
