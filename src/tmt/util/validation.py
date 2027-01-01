from __future__ import annotations

from typing import Any, Generator, Self, TYPE_CHECKING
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
            lambda n, v: texts.VAL_ARR_SHAPE(n, v.shape, shape)
        )

    def dtype(self, dtype: mx.Dtype) -> Self:
        return self.expect(lambda v: v.dtype == dtype, lambda n, v: texts.VAL_ARR_DTYPE(n, v.dtype, dtype))

    def like(self, other: mx.array) -> Self: return self.shape(other.shape).dtype(other.dtype)

class Path(Value):
    type = types.convert(types.FilePath)

    def holds(self, passes: Callable[[pathlib.Path], Any], text: Callable[[types.FilePath], str]) -> Self:
        return self.expect(lambda v: passes(pathlib.Path(v)), lambda _, v: text(v))

    def exists(self) -> Self: return self.holds(pathlib.Path.exists, texts.VAL_PATH_EXISTS)
    def missing(self) -> Self: return self.holds(lambda p: not p.exists(), texts.VAL_PATH_NOTEXISTS)

    def file(self) -> Self: return self.exists().holds(pathlib.Path.is_file, texts.VAL_PATH_NOTFILE)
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

# globs

def globs(**patterns: str) -> None:
    import glob

    for role, pattern in patterns.items():
        matched = [path for path in glob.iglob(pattern, recursive = True) if os.path.isfile(path)]

        hint = 'Add text files that match it, or give another glob (--help lists the option)'
        require(matched, lambda: texts.VAL_GLOB_NONE(role, pattern), hint)
        require(any(os.path.getsize(path) for path in matched), lambda: texts.VAL_GLOB_EMPTY(role, pattern), hint)
