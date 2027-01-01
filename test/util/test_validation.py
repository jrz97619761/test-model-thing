from __future__ import annotations
import dataclasses
import os

from types import NoneType
from typing import Annotated, Any
from collections import abc
from collections.abc import Callable

import mlx.core as mx
import pytest

import helpers.util as helpers

from tmt.util import validation
from tmt.util import files
from tmt.util.base import texts
from tmt.util.base.errors import TMTError
from tmt.util.validation import Array, Iterable, Mapping, Number, Path, String, Validated, Value

show = TMTError.show  # the real renderer, taken before plain_errors swaps it out

@dataclasses.dataclass(frozen = True)
class Nested(Validated):
    size: Annotated[int, Number().positive()]

@dataclasses.dataclass(frozen = True)
class Something(Validated):
    number: Annotated[int, Number().greater_than(0).less_than(10).not_in([5])]
    text: Annotated[str, String().nonempty()]
    nested: Nested
    array: Annotated[mx.array, Array().dtype(mx.float32)]
    inside: Annotated[int | None, Number().positive()] = None
    outside: Annotated[int, Number().positive()] | None = None

    def check(self) -> None: validation.require(self.number != self.nested.size, 'number should differ from nested.size')

def something(**changes: Any) -> Something:
    return Something(**{'number': 1, 'text': 'a', 'nested': Nested(2), 'array': mx.zeros((2, )), **changes})


def test_utf8():
    assert files.encode_text('café', 'prompt') == 'café'.encode('utf-8')
    with pytest.raises(TMTError, match = "Received invalid UTF8 text: prompt"): files.encode_text('\udcff', 'prompt')

@pytest.mark.parametrize(('actual', 'missing', 'extra'), [
    ({'a': 1, 'b': 2}, True, False),
    ({}, False, True),
], ids = ['allow-extra', 'allow-missing'])
def test_key_difference_flags(actual: dict[str, int], missing: bool, extra: bool):
    validation.key_difference(actual, ['a'], 'map', missing = missing, extra = extra)

def test_keys():
    validation.key_optional({'a': 1, 'b': 2}, ['a'], ['b'], 'map')
    with helpers.fails(texts.VAL_DICT_DIFF_MISSING('map', ['a'], ['a'])): validation.key_optional({'b': 2}, ['a'], ['b'], 'map')
    with helpers.fails(texts.VAL_DICT_DIFF_EXTRA('map', ['c'], ['a', 'b'])): validation.key_optional({'a': 1, 'c': 3}, ['a'], ['b'], 'map')

def test_passing_checks_build_no_message(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    for name in dir(texts):
        if name.startswith('VAL_'): monkeypatch.setattr(texts, name, forbid_call)

    validation.instance(1, int, 'n')
    validation.none(None, 'n')
    validation.equality(1, 1, 'n')
    validation.finite(1.5)
    validation.bounded(1, 'eq', 1)
    validation.positive(1)
    validation.seed(0)
    validation.iterable_nonempty([1])
    validation.iterable_length([1], [2])
    validation.iterable_elements((1, ), [1])
    validation.set_comparison({1}, 'eq', {1})
    validation.key_exists('a', {'a': 1})
    validation.key_difference({'a': 1}, ['a'], 'map', banned = ['b'])
    validation.string_publicvar('a')
    validation.path_dir(mock_workspace.cwd)

    Value(1).instance(int).equals(1).not_equals(2).one_of([1]).not_in([2])
    Number(1).integer().finite().positive().nonnegative().greater_than(0).at_least(1).less_than(2).at_most(1).valid_seed()
    String('a').nonempty().length(1).public().valid_filename()
    Iterable([1]).unique().each(Number().positive())
    Mapping({'a': 1}).has('a').keys(['a'], banned = ['b'])
    Array(mx.zeros((2, ))).shape((None, )).dtype(mx.float32).like(mx.zeros((2, )))
    Path(mock_workspace.cwd).exists().directory().empty().parent().writable().not_checkpoint('a config')
    Path(mock_workspace.get('absent')).missing().differs_from(mock_workspace.cwd)
    something()

def test_array_shape_itemises_only_a_mismatch(monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall):
    array = mx.zeros((2, 3))

    with helpers.fails(texts.VAL_ARR_SHAPE('weights', (2, 3), (None, 4), mx.float32, mx.float32)):
        validation.array_shape(array, (None, 4), mx.float32, 'weights')

    monkeypatch.setattr(validation, 'expectall', forbid_call)
    validation.array_shape(array, (None, 3), mx.float32, 'weights')

def test_error_str_has_no_markup():
    with pytest.raises(TMTError) as info: validation.positive(-1, 'Loss')

    assert str(info.value) == 'Expected positive number > 0 for Loss, instead of nonpositive number -1'
    assert '[bold]' in info.value.format_message()

@pytest.mark.parametrize('check', [
    validation.path_exists,
    lambda text: validation.key_difference({text: 1}, [], 'config'),
], ids = ['received', 'expected'])
@pytest.mark.parametrize('text', [
    'data/[ab].tx', 'data/[/x]*', 'x\\[red]', 'end\\'
], ids = ['tag', 'closing-tag', 'escaped-tag', 'trailing-backslash'])
def test_error_prints_user_text_as_typed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    check: Callable[[str], None], text: str
):
    monkeypatch.delenv('FORCE_COLOR', raising = False)
    with pytest.raises(TMTError) as info: check(text)

    assert text in str(info.value)
    show(info.value)
    assert text in capsys.readouterr().err

def test_checks_accept_mixed_types():
    validation.iterable_elements(('a', ), ['a', 1])
    validation.key_difference({'a': 0, 1: 0}, ['a', 1], 'map')

    with helpers.fails(texts.VAL_ITER_ELEMENT('Element', 'z', ['a', 1], False)): validation.iterable_elements(('z', ), ['a', 1])
    with helpers.fails(texts.VAL_DICT_DIFF_EXTRA('map', ['b', 1], [])): validation.key_difference({'b': 0, 1: 0}, [], 'map')
    with helpers.fails(texts.VAL_DICT_DIFF_MISSING('map', ['a', 1], ['a', 1])): validation.key_difference({}, ['a', 1], 'map')

# chained checks

@pytest.mark.parametrize('name', ['inside', 'outside'])
def test_validated_accepts(name: str):
    assert getattr(something(**{name: None}), name) is None
    assert getattr(something(**{name: 3}), name) == 3

@pytest.mark.parametrize(('changes', 'message'), [
    ({'number': 1.5}, texts.VAL_INSTANCE('Something.number', float, int)),
    ({'number': True}, texts.VAL_INSTANCE('Something.number', bool, int)),
    ({'number': 0}, texts.VAL_NUMBER_BOUNDED('Something.number', 0, '> 0')),
    ({'number': 10}, texts.VAL_NUMBER_BOUNDED('Something.number', 10, '< 10')),
    ({'number': 5}, texts.VAL_ITER_ELEMENT('Something.number', 5, [5], True)),
    ({'text': None}, texts.VAL_INSTANCE('Something.text', NoneType, str)),
    ({'text': ''}, texts.VAL_ITER_NONEMPTY('Something.text', False)),
    ({'nested': {'size': 2}}, texts.VAL_INSTANCE('Something.nested', dict, Nested)),
    ({'array': [0.0]}, texts.VAL_INSTANCE('Something.array', list, mx.array)),
    ({'array': mx.zeros((2, ), dtype = mx.int32)}, texts.VAL_ARR_SHAPE('Something.array', (2, ), (2, ), mx.int32, mx.float32)),
    ({'inside': 0}, texts.VAL_NUMBER_POSITIVE('Something.inside', 0, True)),
    ({'outside': 0}, texts.VAL_NUMBER_POSITIVE('Something.outside', 0, True)),
    ({'outside': 1.5}, texts.VAL_INSTANCE('Something.outside', float, int | None)),
    ({'number': 2}, 'number should differ from nested.size'),
], ids = [
    'float', 'bool', 'greater-than', 'less-than', 'not-in', 'text-none', 'text-empty', 'nested-type', 'array-type', 'array-dtype',
    'optional-inside', 'optional-outside', 'optional-type', 'between-fields'
])
def test_validated_rejects(changes: dict[str, Any], message: str):
    valid = something()
    with helpers.fails(message): something(**changes)
    with helpers.fails(message): dataclasses.replace(valid, **changes)

def test_validated_nested_checks_itself():
    with helpers.fails(texts.VAL_NUMBER_POSITIVE('Nested.size', 0, True)): Nested(0)

def test_extending_a_template_keeps_the_original():
    shared = Number().positive()
    small = shared.less_than(5)

    shared(9, 'n')
    with helpers.fails(texts.VAL_NUMBER_BOUNDED('n', 9, '< 5')): small(9, 'n')
    with helpers.fails(texts.VAL_NUMBER_POSITIVE('n', 0, True)): small(0, 'n')

ARRAY = mx.zeros((2, 3))

@pytest.mark.parametrize(('check', 'valid', 'invalid', 'message'), [
    (lambda v: Value(v, 'n').instance(int | None), None, 'a', texts.VAL_INSTANCE('n', str, int | None)),
    (lambda v: Value(v, 'n').instance(int), 1, True, texts.VAL_INSTANCE('n', bool, int)),
    (lambda v: Value(v, 'n').instance(bool | int), True, 1.5, texts.VAL_INSTANCE('n', float, bool | int)),
    (lambda v: Value(v, 'n').equals(1), 1, 2, texts.VAL_EQUALITY('n', 2, 1, False)),
    (lambda v: Value(v, 'n').not_equals(1), 2, 1, texts.VAL_EQUALITY('n', 1, 1, True)),
    (lambda v: Value(v, 'n').one_of('ab'), 'a', 'c', texts.VAL_ITER_ELEMENT('n', 'c', 'ab', False)),
    (lambda v: Value(v, 'n').not_in('ab'), 'c', 'a', texts.VAL_ITER_ELEMENT('n', 'a', 'ab', True)),

    (lambda v: Number(v), 1.5, 'a', texts.VAL_INSTANCE('Number', str, int | float)),
    (lambda v: Number(v, 'n'), 1, True, texts.VAL_INSTANCE('n', bool, int | float)),
    (lambda v: Number(v, 'n').integer(), 1, 1.5, texts.VAL_INSTANCE('n', float, int)),
    (lambda v: Number(v, 'n').finite(), 1.5, float('inf'), texts.VAL_NUMBER_FINITE('n', float('inf'))),
    (lambda v: Number(v, 'n').positive(), 1, 0, texts.VAL_NUMBER_POSITIVE('n', 0, True)),
    (lambda v: Number(v, 'n').nonnegative(), 0, -1, texts.VAL_NUMBER_POSITIVE('n', -1, False)),
    (lambda v: Number(v, 'n').greater_than(3), 4, 3, texts.VAL_NUMBER_BOUNDED('n', 3, '> 3')),
    (lambda v: Number(v, 'n').at_least(3), 3, 2, texts.VAL_NUMBER_BOUNDED('n', 2, '>= 3')),
    (lambda v: Number(v, 'n').less_than(3), 2, 3, texts.VAL_NUMBER_BOUNDED('n', 3, '< 3')),
    (lambda v: Number(v, 'n').at_most(3), 3, 4, texts.VAL_NUMBER_BOUNDED('n', 4, '<= 3')),
    (lambda v: Number(v, 'n').valid_seed(), 0, -1, texts.VAL_NUMBER_SEED('n', -1)),
    (lambda v: Number(v, 'n').valid_seed(), 2 ** 64 - 1, 2 ** 64, texts.VAL_NUMBER_SEED('n', 2 ** 64)),

    (lambda v: String(v, 'n'), '', 1, texts.VAL_INSTANCE('n', int, str)),
    (lambda v: String(v, 'n').nonempty(), 'a', '', texts.VAL_ITER_NONEMPTY('n', False)),
    (lambda v: String(v, 'n').length(2), 'ab', 'a', texts.VAL_ITER_LENGTH('n', 1, 2)),
    (lambda v: String(v, 'n').public(), 'a_', '_a', texts.VAL_STR_PUBLICVAR('_a', 'n')),
    (lambda v: String(v).valid_filename(), 'a', '', texts.VAL_STR_FILENAME('', 'it is empty')),
    (lambda v: String(v).valid_filename(), '.a', '..', texts.VAL_STR_FILENAME('..', 'it stands for a folder')),
    (lambda v: String(v).valid_filename(), 'a.b', 'a/b', texts.VAL_STR_FILENAME('a/b', 'it holds a slash or a null character')),
    (lambda v: String(v).valid_filename(), 'a b', 'a\nb', texts.VAL_STR_FILENAME('a\nb', 'it holds control characters')),
    (lambda v: String(v).valid_filename(), 'é' * 100, 'é' * 101, texts.VAL_STR_FILENAME('é' * 101, 'it is over 200 bytes')),

    (lambda v: Iterable(v, 'n'), (), 1, texts.VAL_INSTANCE('n', int, abc.Iterable)),
    (lambda v: Iterable(v, 'n').unique(), [1, 2], [1, 1], texts.VAL_ITER_LENGTH('n', 2, 1)),
    (lambda v: Iterable(v, 'n').each(Number().positive()), [1, 2], [1, 0], texts.VAL_NUMBER_POSITIVE('n[1]', 0, True)),

    (lambda v: Mapping(v, 'n'), {}, [], texts.VAL_INSTANCE('n', list, dict)),
    (lambda v: Mapping(v, 'n').has('a'), {'a': 1}, {'b': 1}, texts.VAL_DICT_KEY('n', 'a', ['b'])),
    (lambda v: Mapping(v, 'n').keys(['a'], ['b']), {'a': 1}, {'b': 1}, texts.VAL_DICT_DIFF_MISSING('n', ['a'], ['a'])),
    (lambda v: Mapping(v, 'n').keys(['a'], ['b']), {'a': 1, 'b': 1}, {'a': 1, 'c': 1}, texts.VAL_DICT_DIFF_EXTRA('n', ['c'], ['a', 'b'])),
    (
        lambda v: Mapping(v, 'n').keys(['a'], banned = ['b'], extra = True),
        {'a': 1, 'c': 1}, {'a': 1, 'b': 1}, texts.VAL_DICT_DIFF_BANNED('n', ['b'], ['a'])
    ),

    (lambda v: Array(v, 'n'), ARRAY, [1], texts.VAL_INSTANCE('n', list, mx.array)),
    (lambda v: Array(v, 'n').shape((None, 3)), ARRAY, ARRAY.T, texts.VAL_ARR_SHAPE('n', (3, 2), (None, 3), mx.float32, mx.float32)),
    (lambda v: Array(v, 'n').shape((2, 3)), ARRAY, ARRAY[0], texts.VAL_ARR_SHAPE('n', (3, ), (2, 3), mx.float32, mx.float32)),
    (
        lambda v: Array(v, 'n').dtype(mx.float32),
        ARRAY, ARRAY.astype(mx.int32), texts.VAL_ARR_SHAPE('n', (2, 3), (2, 3), mx.int32, mx.float32)
    ),
    (lambda v: Array(v, 'n').like(ARRAY), ARRAY + 1, ARRAY.T, texts.VAL_ARR_SHAPE('n', (3, 2), (2, 3), mx.float32, mx.float32)),
    (
        lambda v: Array(v, 'n').like(ARRAY),
        ARRAY + 1, ARRAY.astype(mx.int32), texts.VAL_ARR_SHAPE('n', (2, 3), (2, 3), mx.int32, mx.float32)
    ),

    (lambda v: Path(v, 'n'), 'a', 1, texts.VAL_INSTANCE('n', int, str | os.PathLike)),
], ids = [
    'instance', 'instance-bool', 'instance-named-bool', 'equals', 'not-equals', 'one-of', 'not-in',
    'number', 'number-bool', 'integer', 'finite', 'positive', 'nonnegative', 'greater-than', 'at-least', 'less-than', 'at-most',
    'seed-negative', 'seed-large',
    'string', 'nonempty', 'length', 'public',
    'filename-empty', 'filename-folder', 'filename-slash', 'filename-control', 'filename-bytes',
    'iterable', 'unique', 'each', 'mapping', 'has', 'keys-missing', 'keys-extra', 'keys-banned',
    'array', 'shape', 'shape-rank', 'dtype', 'like-shape', 'like-dtype', 'path'
])
def test_checks(check: Callable[[Any], Any], valid: Any, invalid: Any, message: str):
    check(valid)
    with helpers.fails(message): check(invalid)

@pytest.mark.parametrize(('check', 'valid', 'invalid', 'message'), [
    (lambda path: path.exists(), 'file', 'absent', texts.VAL_PATH_EXISTS),
    (lambda path: path.missing(), 'absent', 'file', texts.VAL_PATH_NOTEXISTS),
    (lambda path: path.file(), 'file', 'empty', texts.VAL_PATH_NOTFILE),
    (lambda path: path.file(), 'file', 'absent', texts.VAL_PATH_EXISTS),
    (lambda path: path.directory(), 'empty', 'file', texts.VAL_PATH_NOTDIR),
    (lambda path: path.directory(), 'empty', 'absent', texts.VAL_PATH_EXISTS),
    (lambda path: path.empty(), 'empty', '', texts.VAL_PATH_EMPTY),
    (lambda path: path.parent(), 'absent', 'absent/file', texts.VAL_PATH_PARENT),
    (lambda path: path.writable(), 'empty/file', 'locked/file', lambda path: texts.VAL_PATH_UNWRITABLE(path.resolve().parent)),
    (lambda path: path.differs_from(path.value.with_name('file')), 'absent', 'file', texts.VAL_PATH_OUTPUT),
    (
        lambda path: path.not_checkpoint('a config'),
        'model.json', 'model.safetensors', lambda path: texts.VAL_PATH_CHECKPOINT(path, 'a config')
    ),
], ids = [
    'exists', 'missing', 'file', 'file-absent', 'directory', 'directory-absent', 'empty', 'parent', 'writable',
    'differs-from', 'not-checkpoint'
])
def test_path_checks(
    mock_workspace: helpers.MockWorkspace,
    check: Callable[[Path], Any], valid: str, invalid: str, message: Callable[[Any], str]
):
    mock_workspace.write('file', '')
    mock_workspace.mkdir('empty')
    mock_workspace.mkdir('locked')
    mock_workspace.get('locked').chmod(0o500)

    check(Path(mock_workspace.get(valid)))
    path = mock_workspace.get(invalid)
    with helpers.fails(message(path)): check(Path(path))
