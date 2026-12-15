import tmt.util.validation as validation

import json
from typing import Any, Literal
from pathlib import Path

# text

def read_text(path: validation.FilePath) -> str:
    with open(path, encoding = 'utf-8') as file:
        with validation.trycatch(UnicodeDecodeError, f'\'{path}\' is not valid UTF-8 text', True):
            return file.read()

def write_text(path: validation.FilePath, text: str, exclusive: bool = False) -> str:
    with open(path, 'x' if exclusive else 'w', encoding = 'utf-8') as file: file.write(text)
    return text

# jsons

def read_json(path: validation.FilePath) -> Any:
    with open(path, encoding = 'utf-8') as file:
        with validation.trycatch((ValueError, RecursionError), f'invalid json in path \'{path}\'', True):
            return json.load(file)

def write_json(path: validation.FilePath, obj: Any, exclusive: bool = False) -> Any:
    write_text(path, json.dumps(obj, indent = 4) + '\n', exclusive)
    return obj

def append_jsonl(path: validation.FilePath, row: Any) -> Any:
    with open(path, 'a') as file:
        file.write(json.dumps(row) + '\n')

    return row

# folders

def wipe(path: validation.FilePath, keep_dirs: bool = True) -> None:
    path = Path(path)
    if not path.exists(): return

    if path.is_dir() and not path.is_symlink():
        for item in path.iterdir(): wipe(item, keep_dirs = keep_dirs)
        if not keep_dirs: path.rmdir()

    else: path.unlink()

# timestamp

def stamp(mode: Literal['iso', 'file']):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)

    match mode:
        case 'iso': return now.isoformat()
        case 'file': return now.strftime('%Y%m%dT%H%M%S.%fZ')