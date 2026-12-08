import random
from pathlib import Path

import pytest

from tmt.runtime.checkpoint import ByteFiles
from tmt.util.validation import ValidationError

def test_byte_files_order_and_shared_budget(tmp_path):
    for name, content in (('a', b''), ('b', b'abcd'), ('c', b''), ('d', b'efgh')):
        (tmp_path / name).write_bytes(content)
    (tmp_path / 'directory').mkdir()
    pattern = str(tmp_path / '*')
    files = ByteFiles(pattern)

    assert [Path(path).name for path in files.paths] == ['a', 'b', 'c', 'd', 'directory']
    assert files.filenames() == [str((tmp_path / name).resolve()) for name in ('a', 'b', 'c', 'd', 'directory')]
    assert list(files.get()) == [b'abcd', b'efgh']
    assert list(files.get(6)) == [b'abcd', b'ef']
    assert list(ByteFiles.load(pattern, 1)) == [b'a']
    assert list(files.get(0)) == []
    assert files.validate(2) is files

def test_byte_files_filenames_follow_links(tmp_path, monkeypatch):
    real = tmp_path / 'real'; real.mkdir()
    (real / 'a').write_bytes(b'a')
    (real / 'target').write_bytes(b't')
    (tmp_path / 'linked').symlink_to(real, target_is_directory = True)
    (real / 'b').symlink_to(real / 'target')
    monkeypatch.chdir(tmp_path)

    # a linked directory, a linked file, and a relative pattern all resolve as Path.resolve would
    files = ByteFiles('linked/*')
    assert files.filenames() == [str(Path(path).resolve()) for path in files.paths]
    assert files.filenames() == [str(real.resolve() / name) for name in ('a', 'target', 'target')]

def test_byte_files_empty_selection_and_unmatched(tmp_path):
    (tmp_path / 'empty').write_bytes(b'')
    (tmp_path / 'directory').mkdir()
    for name in ('empty', 'directory'):
        files = ByteFiles(str(tmp_path / name))
        assert list(files.get()) == []
        with pytest.raises(ValidationError, match = 'at least 1 byte pair'):
            files.validate()
    with pytest.raises(ValidationError, match = 'no files matched glob'):
        ByteFiles(str(tmp_path / 'missing*'))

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

def test_byte_files_copy_is_independent(tmp_path):
    for name in 'abc': (tmp_path / name).write_bytes(name.encode())
    files = ByteFiles(str(tmp_path / '*'))
    original = list(files.paths)
    (tmp_path / 'd').write_bytes(b'd')
    copy = files.copy()
    copy.shuffle(11)
    assert files.paths == original
    assert sorted(copy.paths) == original and copy.pattern == files.pattern

@pytest.mark.parametrize(('content', 'size', 'merges', 'ok'), [
    (b'x', -1, None, False),
    (b'abcd', 1, None, False),
    (b'abcd', 2, None, True),
    (b'ab', -1, [(97, 98)], False),
    (b'abc', -1, [(97, 98)], True),
], ids = ['one-byte', 'budget-cut', 'budget-pair', 'bpe-single-token', 'bpe-two-tokens'])
def test_byte_files_validate_needs_scoreable_pair(tmp_path, content, size, merges, ok):
    from tmt.model.tokenizers import BPE, Tokenizer

    (tmp_path / 'data').write_bytes(content)
    files = ByteFiles(str(tmp_path / 'data'))
    tokenizer = Tokenizer() if merges is None else BPE(merges)
    if ok: assert files.validate(size, tokenizer) is files
    else:
        with pytest.raises(ValidationError, match = 'at least 1 byte pair'):
            files.validate(size, tokenizer)

def test_byte_files_read_is_bounded_by_budget(tmp_path, monkeypatch):
    import builtins

    for name, content in (('a', b''), ('b', b'abcdefghij'), ('c', b'klmnopqrst')):
        (tmp_path / name).write_bytes(content)
    files = ByteFiles(str(tmp_path / '*'))
    original = builtins.open
    reads = []

    class Spy:
        def __init__(self, file): self.file = file
        def __enter__(self): return self
        def __exit__(self, *args): self.file.close()
        def read(self, size = -1):
            reads.append(size)
            return self.file.read(size)

    def spy(file, *args, **kwargs):
        handle = original(file, *args, **kwargs)
        return Spy(handle) if Path(file).parent == tmp_path else handle

    monkeypatch.setattr(builtins, 'open', spy)
    assert list(files.get(12)) == [b'abcdefghij', b'kl']
    assert reads == [12, 12, 2]
    reads.clear()
    assert list(files.get(1)) == [b'a']
    assert reads == [1, 1]
    reads.clear()
    assert list(files.get()) == [b'abcdefghij', b'klmnopqrst']
    assert reads == [-1, -1, -1]
