from __future__ import annotations
import json
import os
import stat
from pathlib import Path

import pytest

import helpers.util as helpers

from tmt.util import files

from tmt.util.files import read_json, read_text, write_text
from tmt.util.base import texts


def test_read_json_decodes_utf8(mock_workspace: helpers.MockWorkspace):
    path = mock_workspace.get('data.json')
    mock_workspace.write('data.json', '{"prompt": "café"}'.encode('utf-8'))
    assert read_json(path) == {'prompt': 'café'}

@pytest.mark.parametrize(('contents', 'error'), [
    (b'{', json.JSONDecodeError('', '', 0)),
    ('{"prompt": "café"}'.encode('latin-1'), UnicodeDecodeError('utf-8', b'', 0, 0, '')),
    (b'1' * 5000, ValueError()),
], ids = ['broken', 'latin-1', 'long-int'])
def test_read_json_rejects_invalid(mock_workspace: helpers.MockWorkspace, contents: bytes, error: Exception):
    path = mock_workspace.get('data.json')
    mock_workspace.write('data.json', contents)
    with helpers.fails(texts.VAL_TRYCATCH(error, texts.FILES_INVALID_JSON(path))): read_json(path)

def test_read_json_rejects_nested(mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch):
    from tmt.util import files

    def deep(file): raise RecursionError('maximum recursion depth exceeded')

    # Python 3.14 bounds recursion by C stack size, so deep nesting alone may parse
    monkeypatch.setattr(files.json, 'load', deep)
    path = mock_workspace.get('data.json')
    mock_workspace.write('data.json', b'[[]]')
    with helpers.fails(texts.VAL_TRYCATCH(RecursionError(), texts.FILES_INVALID_JSON(path))): read_json(path)

def test_text_round_trip(mock_workspace: helpers.MockWorkspace):
    path = mock_workspace.get('note.txt')
    write_text(path, 'café\n')
    assert read_text(path) == 'café\n'
    with pytest.raises(FileExistsError): write_text(path, 'x', exclusive = True)

    path.write_bytes('café'.encode('latin-1'))
    error = UnicodeDecodeError('utf-8', b'', 0, 0, '')
    with helpers.fails(texts.VAL_TRYCATCH(error, texts.FILES_INVALID_UTF8(path))): read_text(path)

def test_write_json_round_trip_and_keeps_mode(mock_workspace: helpers.MockWorkspace):
    path = mock_workspace.get('data.json')
    data = {'prompt': 'café', 'values': [1, 2]}
    reference = mock_workspace.get('reference.json')
    reference.write_text('', encoding = 'utf-8')

    assert files.write_json(path, data, exclusive = True) is data
    assert path.read_text(encoding = 'utf-8') == json.dumps(data, indent = 4) + '\n'
    assert read_json(path) == data

    if os.name == 'posix':
        assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)
        path.chmod(0o640)

    assert files.write_json(path, {'values': []}) == {'values': []}
    assert read_json(path) == {'values': []}
    if os.name == 'posix':
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert set(mock_workspace.iterdir()) == {path, reference}

@pytest.mark.parametrize('dangling', [False, True], ids = ['existing-target', 'missing-target'])
def test_write_through_symlink(mock_workspace: helpers.MockWorkspace, dangling: bool):
    target = mock_workspace.get('target.txt')
    if not dangling: target.write_text('old', encoding = 'utf-8')
    link = mock_workspace.get('link.txt')
    try: link.symlink_to(target.name)
    except (NotImplementedError, OSError): pytest.skip('symlinks unavailable')

    with pytest.raises(FileExistsError): write_text(link, 'exclusive', exclusive = True)
    assert link.is_symlink()
    assert target.exists() == (not dangling)

    assert write_text(link, 'new') == 'new'
    assert link.is_symlink()
    assert target.read_text(encoding = 'utf-8') == 'new'
    assert set(mock_workspace.iterdir()) == {target, link}

def test_exclusive_write_does_not_overwrite_a_concurrent_creator(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch
):
    path = mock_workspace.get('data.json')
    link = os.link

    def competing_create(source, destination):
        Path(destination).write_text('winner', encoding = 'utf-8')
        link(source, destination)

    monkeypatch.setattr(os, 'link', competing_create)
    with pytest.raises(FileExistsError): files.write_json(path, {'value': 1}, exclusive = True)
    assert path.read_text(encoding = 'utf-8') == 'winner'
    assert list(mock_workspace.iterdir()) == [path]

@pytest.mark.parametrize('exists', [False, True], ids = ['new', 'existing'])
@pytest.mark.parametrize('failure', ['interrupt', 'fsync', 'replace'])
def test_atomic_output_cleans_up_after_failure(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    exists: bool, failure: str
):
    path = mock_workspace.get('sample.bin')
    if exists: path.write_bytes(b'original')
    error = KeyboardInterrupt if failure == 'interrupt' else OSError

    def fail(*args, **kwargs): raise error('injected failure')

    if failure != 'interrupt': monkeypatch.setattr(os, failure, fail)

    with pytest.raises(error, match = 'injected failure'):
        with files.atomic_output(path) as temp:
            temp.write_bytes(b'partial')
            if failure == 'interrupt': fail()

    if exists:
        assert path.read_bytes() == b'original'
        assert list(mock_workspace.iterdir()) == [path]
    else:
        assert list(mock_workspace.iterdir()) == []

def test_write_bytes_replaces_the_whole_file(mock_workspace: helpers.MockWorkspace):
    path = mock_workspace.get('sample.bin')
    mock_workspace.write('sample.bin', b'old output')
    assert files.write_bytes(path, b'\0\xff') == 2
    assert path.read_bytes() == b'\0\xff'
    assert list(mock_workspace.iterdir()) == [path]

def test_append_jsonl_starts_after_a_half_written_line(mock_workspace: helpers.MockWorkspace):
    path = mock_workspace.get('log.jsonl')
    for row in ({'step': 1}, {'step': 2}): files.append_jsonl(path, row)
    path.write_text(path.read_text() + '{"ste')
    files.append_jsonl(path, {'step': 3})

    assert files.read_jsonl(path) == [{'step': 1}, {'step': 2}, {'step': 3}]
    assert path.read_text().count('\n') == 4  # no blank lines between whole ones
