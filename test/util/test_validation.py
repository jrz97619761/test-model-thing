from __future__ import annotations
import pytest

from collections.abc import Callable

import helpers.util as helpers

from tmt.util import validation
from tmt.util import files
from tmt.util.base import texts
from tmt.util.base.errors import TMTError

show = TMTError.show  # the real renderer, taken before plain_errors swaps it out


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
    with pytest.raises(TMTError, match = "for map, instead of having missing keys 'a'"): validation.key_optional({'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(TMTError, match = "for map, instead of having extra keys 'c'"): validation.key_optional({'a': 1, 'c': 3}, ['a'], ['b'], 'map')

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

def test_array_shape_itemises_only_a_mismatch(monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall):
    import mlx.core as mx
    array = mx.zeros((2, 3))

    with pytest.raises(TMTError, match = 'matching array shape/dtype'):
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

    with pytest.raises(TMTError, match = 'unknown value z'): validation.iterable_elements(('z', ), ['a', 1])
    with pytest.raises(TMTError, match = 'having extra keys'): validation.key_difference({'b': 0, 1: 0}, [], 'map')
    with pytest.raises(TMTError, match = 'having missing keys'): validation.key_difference({}, ['a', 1], 'map')

@pytest.mark.parametrize(('contents', 'message'), [
    (None, 'with no matching files'), (b'', 'with only empty files'),
], ids = ['none', 'empty'])
def test_glob_hint(mock_workspace: helpers.MockWorkspace, contents: bytes | None, message: str):
    if contents is not None: mock_workspace.write('doc.txt', contents)

    with pytest.raises(TMTError, match = message) as error: validation.globs(train = str(mock_workspace.get('*.txt')))
    assert 'give another glob' in error.value.hint
