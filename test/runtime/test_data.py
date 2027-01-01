from __future__ import annotations
import random
from pathlib import Path
from types import NoneType

import pytest

import helpers.util as helpers

from tmt.runtime.checkpoint import ByteFiles
from tmt.util.base import texts


def test_byte_files_order_and_shared_budget(mock_workspace: helpers.MockWorkspace):
    for name, content in (('a', b''), ('b', b'abcd'), ('c', b''), ('d', b'efgh')):
        mock_workspace.write(name, content)
    mock_workspace.mkdir('directory')
    pattern = str(mock_workspace.get('*'))
    files = ByteFiles(pattern)

    assert [Path(path).name for path in files.paths] == ['a', 'b', 'c', 'd', 'directory']
    assert files.filenames() == [str(mock_workspace.resolve(name)) for name in ('a', 'b', 'c', 'd')]
    assert list(files.get()) == [b'abcd', b'efgh']
    assert list(files.get(6)) == [b'abcd', b'ef']
    assert list(ByteFiles.load(pattern, 1)) == [b'a']
    assert list(files.get(0)) == []
    assert files.validate(2) is files

def test_byte_files_budget_needs_a_byte_pair(mock_workspace: helpers.MockWorkspace):
    mock_workspace.write('doc', b'abcd')
    pattern = str(mock_workspace.get('doc'))
    files = ByteFiles(pattern)
    with helpers.fails(texts.VAL_NUMBER_POSITIVE('Byte documents', 0, True)): files.validate(1)
    with helpers.fails(texts.VAL_NUMBER_POSITIVE(f'Byte documents (eval glob {pattern!r}, byte budget 1)', 0, True)):
        files.validate(1, 'eval')

@pytest.mark.parametrize(('budget', 'message'), [
    (None, texts.VAL_INSTANCE('Byte budget', NoneType, int | float)),
    (4.5, texts.VAL_INSTANCE('Byte budget', float, int)),
], ids = ['none', 'float'])
def test_byte_files_budget_is_a_whole_number(mock_workspace: helpers.MockWorkspace, budget: float | None, message: str):
    mock_workspace.write('doc', b'abcd')
    with helpers.fails(message): ByteFiles(str(mock_workspace.get('doc'))).validate(budget)

def test_byte_files_empty_selection_and_unmatched(mock_workspace: helpers.MockWorkspace):
    mock_workspace.write('empty', b'')
    mock_workspace.mkdir('directory')
    for name in ('empty', 'directory'):
        files = ByteFiles(str(mock_workspace.get(name)))
        assert list(files.get()) == []
        with helpers.fails(texts.VAL_NUMBER_POSITIVE('Byte documents', 0, True)): files.validate()
    missing = str(mock_workspace.get('missing*'))
    with helpers.fails(texts.VAL_GLOB_NONE('Globs', missing)): ByteFiles(missing)


def test_byte_files_unreadable_file(mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch):
    path = mock_workspace.get('unreadable')
    mock_workspace.write('unreadable', b'data')
    import builtins
    original = builtins.open

    def deny(file, *args, **kwargs):
        if Path(file) == path:
            raise PermissionError('denied')
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', deny)
    with pytest.raises(PermissionError, match = 'denied'):
        ByteFiles(str(path))

def test_byte_files_shuffle_uses_local_seed(mock_workspace: helpers.MockWorkspace):
    for name in ('a', 'b', 'c', 'd', 'e'):
        mock_workspace.write(name, name.encode())
    pattern = str(mock_workspace.get('*'))
    files = ByteFiles(pattern)
    expected = files.paths.copy()
    random.Random(11).shuffle(expected)
    state = random.getstate()
    assert files.shuffle(11) is files
    assert files.paths == expected
    assert random.getstate() == state
    assert ByteFiles(pattern).shuffle(11).paths == expected
