from __future__ import annotations
import random
from pathlib import Path

import pytest

from tmt.runtime.checkpoint import ByteFiles
from tmt.util.base.errors import TMTError


def test_byte_files_order_and_shared_budget(tmp_path):
    for name, content in (('a', b''), ('b', b'abcd'), ('c', b''), ('d', b'efgh')):
        (tmp_path / name).write_bytes(content)
    (tmp_path / 'directory').mkdir()
    pattern = str(tmp_path / '*')
    files = ByteFiles(pattern)

    assert [Path(path).name for path in files.paths] == ['a', 'b', 'c', 'd', 'directory']
    assert files.filenames() == [str((tmp_path / name).resolve()) for name in ('a', 'b', 'c', 'd')]
    assert list(files.get()) == [b'abcd', b'efgh']
    assert list(files.get(6)) == [b'abcd', b'ef']
    assert list(ByteFiles.load(pattern, 1)) == [b'a']
    assert list(files.get(0)) == []
    assert files.validate(2) is files

def test_byte_files_budget_needs_a_byte_pair(tmp_path):
    (tmp_path / 'doc').write_bytes(b'abcd')
    pattern = str(tmp_path / 'doc')
    files = ByteFiles(pattern)
    with pytest.raises(TMTError, match = 'Byte documents, instead'):
        files.validate(1)
    with pytest.raises(TMTError) as error: files.validate(1, 'eval')
    assert f'Byte documents (eval glob {pattern!r}, byte budget 1)' in str(error.value)

def test_byte_files_empty_selection_and_unmatched(tmp_path):
    (tmp_path / 'empty').write_bytes(b'')
    (tmp_path / 'directory').mkdir()
    for name in ('empty', 'directory'):
        files = ByteFiles(str(tmp_path / name))
        assert list(files.get()) == []
        with pytest.raises(TMTError, match = '> 0 for Byte documents'):
            files.validate()
    missing = str(tmp_path / 'missing*')
    with pytest.raises(TMTError) as error: ByteFiles(missing)
    assert f'glob Globs with no matching files: {missing}' in str(error.value)


def test_byte_files_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / 'unreadable'
    path.write_bytes(b'data')
    import builtins
    original = builtins.open

    def deny(file, *args, **kwargs):
        if Path(file) == path:
            raise PermissionError('denied')
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', deny)
    with pytest.raises(PermissionError, match = 'denied'):
        ByteFiles(str(path))

def test_byte_files_shuffle_uses_local_seed(tmp_path):
    for name in ('a', 'b', 'c', 'd', 'e'):
        (tmp_path / name).write_bytes(name.encode())
    pattern = str(tmp_path / '*')
    files = ByteFiles(pattern)
    expected = files.paths.copy()
    random.Random(11).shuffle(expected)
    state = random.getstate()
    assert files.shuffle(11) is files
    assert files.paths == expected
    assert random.getstate() == state
    assert ByteFiles(pattern).shuffle(11).paths == expected
