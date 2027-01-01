from __future__ import annotations

import operator
import sys

from functools import reduce
from os import PathLike
from types import UnionType, NoneType
from typing import NamedTuple

from typing import (
    Any, Self, Union, Literal, Never, NoReturn,
    TypeAliasType, NewType, TypeVar, TypeVarTuple, TypeGuard,
    Annotated, Unpack, Final, ClassVar, Required, NotRequired,
    get_origin, get_args, is_typeddict, TYPE_CHECKING
)

if sys.version_info >= (3, 13): from typing import ReadOnly, TypeIs

if TYPE_CHECKING: import mlx.core as mx

type ByteData = bytes | bytearray | memoryview
type FilePath = str | PathLike[str]
type ArrayShape = tuple[int | None, ...]
type Fields = dict[str, mx.array | None]

class Entry(NamedTuple):
    '''A registered module, such as a block or a loss, and the description `tmt train list` shows for it.'''

    cls: Any
    desc: str

# helpers

def convert(tp: Any) -> type[Any] | UnionType | tuple[()]:
    '''Converts various type hint classes to be used with isinstance().'''

    while isinstance(tp, (TypeAliasType, NewType, TypeVar, TypeVarTuple)):
        if isinstance(tp, TypeAliasType):
            tp = tp.__value__
        elif isinstance(tp, NewType):
            tp = tp.__supertype__
        elif isinstance(tp, TypeVarTuple):
            tp = tuple[Any, ...]
        elif tp.__constraints__:
            tp = reduce(operator.or_, tp.__constraints__)
        else:
            tp = tp.__bound__ if tp.__bound__ is not None else object

    if tp in (Any, Self): return object
    if tp in (Never, NoReturn): return ()
    if tp is None: return NoneType
    if is_typeddict(tp): return dict

    origin = get_origin(tp)

    if origin in (Annotated, Unpack, Final, ClassVar, Required, NotRequired): return convert(get_args(tp)[0])
    if origin is TypeGuard: return bool
    
    if sys.version_info >= (3, 13):
        if origin is ReadOnly: return convert(get_args(tp)[0])
        if origin is TypeIs: return bool

    if origin is Literal:
        args = get_args(tp)
        if not args: return ()

        types = tuple(dict.fromkeys(type(arg) for arg in args))
        return reduce(operator.or_, types)

    if origin is UnionType or origin is Union:
        args = tuple(convert(arg) for arg in get_args(tp))
        return reduce(operator.or_, args)

    if origin is not None: return origin
    return tp

def tuplify(obj: list[Any] | set[Any] | dict[str, Any] | Any) -> tuple[Any, ...] | dict[str, Any]:
    '''Converts nested iterables and mappings to use tuples rather than lists or another iterable.'''

    if isinstance(obj, dict):
        convert = {}
        for key, value in obj.items(): convert[key] = tuplify(value)
        return convert
    
    if isinstance(obj, (list, set)):
        convert = []
        for item in obj: convert.append(tuplify(item))
        return tuple(convert)

    return obj