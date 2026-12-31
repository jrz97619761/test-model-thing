from __future__ import annotations
import operator
from functools import reduce
from typing import Any, Annotated, NamedTuple, Union, TypeAliasType, NewType, get_origin, get_args, is_typeddict, Iterable, Mapping, TYPE_CHECKING
from types import UnionType, NoneType
from os import PathLike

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

def convert(tp) -> type | UnionType | tuple:
    '''Converts various type hint classes to be used with isinstance().'''

    while isinstance(tp, (TypeAliasType, NewType)):
        tp = tp.__value__ if isinstance(tp, TypeAliasType) else tp.__supertype__

    if tp is Any: return object
    if tp is None: return NoneType

    if is_typeddict(tp): return dict

    origin = get_origin(tp)

    if origin is Annotated: return convert(get_args(tp)[0])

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