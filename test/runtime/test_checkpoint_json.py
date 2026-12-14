import pytest

import json

from tmt.runtime.checkpoint import write_json, read_json

def test_write_json_round_trip(tmp_path):
    import stat

    obj = {'name': 'run', 'values': [1, 2, 3]}
    path = tmp_path / 'data.json'
    assert write_json(path, obj) is obj
    assert path.read_text() == json.dumps(obj, indent = 4) + '\n'
    assert read_json(path) == obj

    path.chmod(0o640)
    replacement = {'name': 'run', 'values': []}
    assert write_json(path, replacement) is replacement
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert read_json(path) == replacement
    assert list(tmp_path.iterdir()) == [path]

def test_write_json_exclusive_conflict(tmp_path):
    path = tmp_path / 'data.json'
    path.write_bytes(b'existing')
    with pytest.raises(FileExistsError): write_json(path, {'value': 1}, exclusive = True)
    assert path.read_bytes() == b'existing'
    assert list(tmp_path.iterdir()) == [path]

    assert write_json(path, {'value': 2}) == {'value': 2}
    assert json.loads(path.read_text()) == {'value': 2}

@pytest.mark.parametrize(('exists', 'failure'), [
    (False, 'write'), (True, 'write'),
    (False, 'interrupt'), (True, 'interrupt'),
    (False, 'fsync'), (True, 'fsync'),
    (False, 'replace'), (True, 'replace'),
    (True, 'chmod'),
], ids = [
    'write-new', 'write-existing', 'interrupt-new', 'interrupt-existing',
    'fsync-new', 'fsync-existing', 'replace-new', 'replace-existing', 'chmod-existing'
])
def test_write_json_atomic_failure(tmp_path, monkeypatch, exists, failure):
    import stat
    from tmt.runtime import checkpoint

    path = tmp_path / 'data.json'
    if exists: path.write_text('{"original": true}')
    if failure == 'chmod': path.chmod(0o640)
    original = path.read_bytes() if exists else None
    entries = set(tmp_path.iterdir())
    error = {'interrupt': KeyboardInterrupt, 'chmod': PermissionError}.get(failure, OSError)
    message = 'injected chmod failure' if failure == 'chmod' else 'injected failure'

    def fail(*args, **kwargs):
        raise error(message)

    def fail_dump(obj, file, *args, **kwargs):
        file.write('{"partial')
        fail()

    with monkeypatch.context() as patch:
        if failure in ('write', 'interrupt'):
            patch.setattr(checkpoint.json, 'dump', fail_dump)
        else:
            patch.setattr(checkpoint.os, failure, fail)
        with pytest.raises(error, match = message):
            checkpoint.write_json(path, {'value': 1})

    assert set(tmp_path.iterdir()) == entries
    assert path.read_bytes() == original if exists else not path.exists()
    if failure == 'chmod':
        assert stat.S_IMODE(path.stat().st_mode) == 0o640