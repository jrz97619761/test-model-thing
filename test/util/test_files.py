import pytest

from tmt.util.files import read_json, read_text, write_text
from tmt.util.validation import ValidationError

def test_read_json_decodes_utf8(tmp_path):
    path = tmp_path / 'data.json'
    path.write_bytes('{"prompt": "café"}'.encode('utf-8'))
    assert read_json(path) == {'prompt': 'café'}

@pytest.mark.parametrize(('contents', 'error'), [
    (b'{', 'JSONDecodeError'),
    ('{"prompt": "café"}'.encode('latin-1'), 'UnicodeDecodeError'),
    (b'1' * 5000, 'ValueError'),
], ids = ['broken', 'latin-1', 'long-int'])
def test_read_json_rejects_invalid(tmp_path, contents, error):
    path = tmp_path / 'data.json'
    path.write_bytes(contents)
    with pytest.raises(ValidationError, match = f'{error}.*invalid json in path .*data\\.json'):
        read_json(path)

def test_read_json_rejects_nested(tmp_path, monkeypatch):
    import tmt.util.files as files

    def deep(file): raise RecursionError('maximum recursion depth exceeded')

    # Python 3.14 bounds recursion by C stack size, so deep nesting alone may parse
    monkeypatch.setattr(files.json, 'load', deep)
    path = tmp_path / 'data.json'
    path.write_bytes(b'[[]]')
    with pytest.raises(ValidationError, match = 'RecursionError.*invalid json in path .*data\\.json'):
        read_json(path)

def test_text_round_trip(tmp_path):
    path = tmp_path / 'note.txt'
    write_text(path, 'café\n')
    assert read_text(path) == 'café\n'
    with pytest.raises(FileExistsError): write_text(path, 'x', exclusive = True)

    path.write_bytes('café'.encode('latin-1'))
    with pytest.raises(ValidationError, match = 'UnicodeDecodeError.*not valid UTF-8 text'): read_text(path)
