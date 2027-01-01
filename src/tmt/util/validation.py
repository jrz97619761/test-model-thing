from __future__ import annotations

from typing import Any, Generator, Literal, Self, TYPE_CHECKING
from collections import abc
from collections.abc import Callable

import copy
import dataclasses
import functools
import math
import os
import pathlib
import typing

from contextlib import contextmanager
from types import UnionType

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

# checks

type Check = Callable[[Any, str], None]  # takes a value and its name, and raises if the value is wrong

UNSET: Any = object()

def fits(value: Any, tp: Any) -> bool:
    '''isinstance(), except that a bool is not taken for an int.'''
    if not isinstance(value, tp): return False
    if not isinstance(value, bool): return True

    allowed = typing.get_args(tp) or (tp, )
    return bool in allowed or int not in allowed

class Value:
    '''A type check and the checks chained after it.

    With a value, as in Number(5, 'dim').positive(), each check runs at once. Without one it is a template, for
    Annotated fields of a Validated dataclass and for each().'''

    type: Any = object

    def __init__(self, value: Any = UNSET, name: str | None = None) -> None:
        self.value, self.name = value, name or type(self).__name__
        self.checks: tuple[Check, ...] = ()

        if value is not UNSET: self.typed(value, self.name)

    def __call__(self, value: Any, name: str) -> None:
        self.typed(value, name)
        for check in self.checks: check(value, name)

    def typed(self, value: Any, name: str) -> None:
        require(fits(value, self.type), lambda: texts.VAL_INSTANCE(name, type(value), self.type))

    def then(self, check: Check) -> Self:
        if self.value is not UNSET:
            check(self.value, self.name)
            return self

        chained = copy.copy(self)  # so extending a shared template leaves it as it was
        chained.checks += (check, )
        return chained

    def expect(self, passes: Callable[[Any], Any], text: Callable[[str, Any], str]) -> Self:
        return self.then(lambda value, name: require(passes(value), lambda: text(name, value)))

    def instance(self, tp: Any) -> Self:
        tp = types.convert(tp)
        return self.expect(lambda v: fits(v, tp), lambda n, v: texts.VAL_INSTANCE(n, type(v), tp))

    def equals(self, other: Any) -> Self:
        return self.expect(lambda v: v == other, lambda n, v: texts.VAL_EQUALITY(n, v, other, False))

    def not_equals(self, other: Any) -> Self:
        return self.expect(lambda v: v != other, lambda n, v: texts.VAL_EQUALITY(n, v, other, True))

    def one_of(self, options: abc.Collection) -> Self:
        return self.expect(lambda v: v in options, lambda n, v: texts.VAL_ITER_ELEMENT(n, v, options, False))

    def not_in(self, options: abc.Collection) -> Self:
        return self.expect(lambda v: v not in options, lambda n, v: texts.VAL_ITER_ELEMENT(n, v, options, True))

class Number(Value):
    type = int | float

    def integer(self) -> Self: return self.instance(int)
    def finite(self) -> Self: return self.expect(math.isfinite, texts.VAL_NUMBER_FINITE)

    def positive(self) -> Self: return self.expect(lambda v: v > 0, lambda n, v: texts.VAL_NUMBER_POSITIVE(n, v, True))
    def nonnegative(self) -> Self: return self.expect(lambda v: v >= 0, lambda n, v: texts.VAL_NUMBER_POSITIVE(n, v, False))

    def greater_than(self, bound: int | float) -> Self:
        return self.expect(lambda v: v > bound, lambda n, v: texts.VAL_NUMBER_BOUNDED(n, v, f'> {bound}'))

    def at_least(self, bound: int | float) -> Self:
        return self.expect(lambda v: v >= bound, lambda n, v: texts.VAL_NUMBER_BOUNDED(n, v, f'>= {bound}'))

    def less_than(self, bound: int | float) -> Self:
        return self.expect(lambda v: v < bound, lambda n, v: texts.VAL_NUMBER_BOUNDED(n, v, f'< {bound}'))

    def at_most(self, bound: int | float) -> Self:
        return self.expect(lambda v: v <= bound, lambda n, v: texts.VAL_NUMBER_BOUNDED(n, v, f'<= {bound}'))

    def valid_seed(self) -> Self: return self.integer().expect(lambda v: 0 <= v < 2 ** 64, texts.VAL_NUMBER_SEED)

class Sized(Value):
    type = abc.Sized

    def nonempty(self) -> Self: return self.expect(len, lambda n, v: texts.VAL_ITER_NONEMPTY(n, False))

    def length(self, size: int) -> Self:
        return self.expect(lambda v: len(v) == size, lambda n, v: texts.VAL_ITER_LENGTH(n, len(v), size))

# leaves room under the usual 255-byte limit for what tmt adds to a name, such as .best.safetensors
FILENAME_BYTES = 200

class String(Sized):
    type = str

    def public(self) -> Self:
        return self.expect(lambda v: not v.startswith('_'), lambda n, v: texts.VAL_STR_PUBLICVAR(v, n))

    def valid_filename(self) -> Self:
        import unicodedata

        def rule(passes: Callable[[str], Any], why: str) -> Check:
            return lambda value, name: require(passes(value), lambda: texts.VAL_STR_FILENAME(value, why))

        return (
            self.then(rule(len, 'it is empty'))
            .then(rule(lambda v: v not in ('.', '..'), 'it stands for a folder'))
            .then(rule(lambda v: not set(v) & set('/\\\0'), 'it holds a slash or a null character'))
            # control characters and line breaks, which would split the rows of a listing
            .then(rule(lambda v: not any(unicodedata.category(c) in ('Cc', 'Zl', 'Zp') for c in v), 'it holds control characters'))
            .then(rule(lambda v: len(v.encode(errors = 'surrogateescape')) <= FILENAME_BYTES, f'it is over {FILENAME_BYTES} bytes'))
        )

class Iterable(Sized):
    type = abc.Iterable

    def unique(self) -> Self:
        return self.expect(lambda v: len(set(v)) == len(v), lambda n, v: texts.VAL_ITER_LENGTH(n, len(v), len(set(v))))

    def each(self, check: Check) -> Self:
        def every(value: Any, name: str) -> None:
            for index, item in enumerate(value): check(item, f'{name}[{index}]')

        return self.then(every)

class Mapping(Sized):
    type = dict

    def has(self, key: Any) -> Self: return self.expect(lambda v: key in v, lambda n, v: texts.VAL_DICT_KEY(n, key, v))

    def keys(
        self, required: abc.Collection, optional: abc.Collection = (), banned: abc.Collection = (), extra: bool = False
    ) -> Self:
        known = [*required, *optional]

        checked = (
            self.expect(lambda v: v.keys() >= set(required), lambda n, v: texts.VAL_DICT_DIFF_MISSING(n, set(required) - set(v), required))
            .expect(lambda v: v.keys().isdisjoint(banned), lambda n, v: texts.VAL_DICT_DIFF_BANNED(n, set(v) & set(banned), required))
        )
        if extra: return checked

        return checked.expect(lambda v: v.keys() <= set(known), lambda n, v: texts.VAL_DICT_DIFF_EXTRA(n, set(v) - set(known), known))

class Array(Value):
    @property
    def type(self) -> Any:
        import mlx.core as mx
        return mx.array

    def shape(self, shape: types.ArrayShape) -> Self:
        '''An axis that is None can have any size.'''

        return self.expect(
            lambda v: len(v.shape) == len(shape) and all(size is None or size == actual for actual, size in zip(v.shape, shape)),
            lambda n, v: texts.VAL_ARR_SHAPE(n, v.shape, shape, v.dtype, v.dtype)
        )

    def dtype(self, dtype: mx.Dtype) -> Self:
        return self.expect(lambda v: v.dtype == dtype, lambda n, v: texts.VAL_ARR_SHAPE(n, v.shape, v.shape, v.dtype, dtype))

    def like(self, other: mx.array) -> Self: return self.shape(other.shape).dtype(other.dtype)

class Path(Value):
    type = types.convert(types.FilePath)

    def holds(self, passes: Callable[[pathlib.Path], Any], text: Callable[[types.FilePath], str]) -> Self:
        return self.expect(lambda v: passes(pathlib.Path(v)), lambda _, v: text(v))

    def exists(self) -> Self: return self.holds(pathlib.Path.exists, texts.VAL_PATH_EXISTS)
    def missing(self) -> Self: return self.holds(lambda p: not p.exists(), texts.VAL_PATH_NOTEXISTS)

    def file(self) -> Self: return self.exists().holds(pathlib.Path.is_file, texts.VAL_PATH_NOTFILE)
    def directory(self) -> Self: return self.exists().holds(pathlib.Path.is_dir, texts.VAL_PATH_NOTDIR)
    def empty(self) -> Self: return self.directory().holds(lambda p: not any(p.iterdir()), texts.VAL_PATH_EMPTY)

    def parent(self) -> Self: return self.holds(lambda p: p.parent.is_dir(), texts.VAL_PATH_PARENT)

    def writable(self) -> Self:
        '''The folder a file would be written in exists and can be written to.'''
        def folder(path: types.FilePath) -> pathlib.Path: return pathlib.Path(path).resolve().parent  # a symlinked output is written where it points

        return self.parent().holds(lambda p: os.access(folder(p), os.W_OK), lambda p: texts.VAL_PATH_UNWRITABLE(folder(p)))

    def differs_from(self, source: types.FilePath) -> Self:
        return self.holds(lambda p: not (p.exists() and p.samefile(source)), lambda p: texts.VAL_PATH_OUTPUT(str(p)))

    def not_checkpoint(self, belongs: str) -> Self:
        return self.holds(lambda p: p.suffix != '.safetensors', lambda p: texts.VAL_PATH_CHECKPOINT(p, belongs))

# dataclasses

@functools.cache
def declared(cls: type) -> list[tuple[str, Any, list[Value]]]:
    '''Each field of a dataclass with the type its hint allows and the checks in its Annotated.'''
    hints = typing.get_type_hints(cls, include_extras = True)

    def checks(hint: Any) -> list[Value]:
        # Annotated[int, ...] | None holds its checks one level down
        parts = typing.get_args(hint) if typing.get_origin(hint) in (typing.Union, UnionType) else (hint, )
        return [check for part in parts for check in getattr(part, '__metadata__', ()) if isinstance(check, Value)]

    return [(field.name, types.convert(hints[field.name]), checks(hints[field.name])) for field in dataclasses.fields(cls)]

class Validated:
    '''Base for a dataclass that checks its fields whenever one is built. `label` is what errors call it.'''

    def __init_subclass__(cls, label: str | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._label = label or cls.__name__

    def __post_init__(self) -> None:
        for field, tp, checks in declared(type(self)):
            value, name = getattr(self, field), f'{self._label}.{field}'
            Value(value, name).instance(tp)

            if value is None: continue  # the hint allows it, so the field is optional
            for check in checks: check(value, name)

        self.check()

    def check(self) -> None:
        '''For rules between fields. Runs once each field is valid by itself.'''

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
    instance(value, abc.Mapping, name)

def iterable(value: Any, name: str = 'Iterable') -> None:
    instance(value, abc.Iterable, name)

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
    require(not pathlib.Path(p).exists(), lambda: texts.VAL_PATH_NOTEXISTS(p))

def path_exists(p: Any) -> None:
    path(p)
    require(pathlib.Path(p).exists(), lambda: texts.VAL_PATH_EXISTS(p))

def path_file(p: Any) -> None:
    path_exists(p)
    require(pathlib.Path(p).is_file(), lambda: texts.VAL_PATH_NOTFILE(p))

def path_dir(p: Any) -> None:
    path_exists(p)
    require(pathlib.Path(p).is_dir(), lambda: texts.VAL_PATH_NOTDIR(p))

def path_nonempty(p: Any) -> None:
    path_dir(p)
    require(any(pathlib.Path(p).iterdir()), lambda: texts.VAL_PATH_NONEMPTY(p))

def path_empty(p: Any) -> None:
    path_dir(p)
    require(not any(pathlib.Path(p).iterdir()), lambda: texts.VAL_PATH_EMPTY(p))

def path_parent(p: Any) -> None:
    path(p)
    require(pathlib.Path(p).parent.is_dir(), lambda: texts.VAL_PATH_PARENT(p))

def path_writable(p: Any) -> None:
    '''The folder a file would be written in exists and can be written to.'''
    path_parent(p)
    folder = pathlib.Path(p).resolve().parent  # a symlinked output is written where it points
    require(os.access(folder, os.W_OK), lambda: texts.VAL_PATH_UNWRITABLE(folder))

def not_checkpoint(p: Any, belongs: str) -> None:
    '''Refuses a checkpoint given where a JSON file belongs, before it is read as one.'''
    path(p)
    require(pathlib.Path(p).suffix != '.safetensors', lambda: texts.VAL_PATH_CHECKPOINT(p, belongs))

def path_output(out: Any, src: Any) -> None:
    path_writable(out)
    path(src)
    
    output = pathlib.Path(out)
    require(not (output.exists() and output.samefile(src)), lambda: texts.VAL_PATH_OUTPUT(str(out)))

def globs(**patterns: str) -> None:
    import glob

    for role, pattern in patterns.items():
        matched = [path for path in glob.iglob(pattern, recursive = True) if os.path.isfile(path)]

        hint = 'Add text files that match it, or give another glob (--help lists the option)'
        require(matched, lambda: texts.VAL_GLOB_NONE(role, pattern), hint)
        require(any(os.path.getsize(path) for path in matched), lambda: texts.VAL_GLOB_EMPTY(role, pattern), hint)
