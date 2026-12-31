from __future__ import annotations
from tmt.util import validation

import json
import math
import os
import stat
import tempfile
from contextlib import contextmanager
from typing import Any, Generator, Literal
from pathlib import Path

from tmt.util.base import texts, types

# complete file writes

@contextmanager
def atomic_output(
    path: types.FilePath, *, exclusive: bool = False, mode: int = 0o666, suffix: str = ''
) -> Generator[Path, None, None]:
    '''Write a complete file, then publish it after the caller closes its writer.'''
    ### atomic output contributed by chiragroy2007 ###

    path = Path(path)
    if not exclusive and path.is_symlink():
        path = path.resolve()

    # A private directory lets the staging file use normal umask-filtered permissions.
    with tempfile.TemporaryDirectory(dir = path.parent, prefix = '.tmt-') as directory:
        temp = Path(directory) / f'output{suffix}'
        temp.touch(mode = mode, exist_ok = False)
        yield temp

        with temp.open('r+b') as file:
            if not exclusive:
                try: existing_mode = stat.S_IMODE(path.stat().st_mode)
                except FileNotFoundError: pass
                else: temp.chmod(existing_mode)

            os.fsync(file.fileno())

        if exclusive:
            # Creating the destination link fails atomically if any entry already exists.
            os.link(temp, path)
        else: temp.replace(path)

def write_bytes(path: types.FilePath, data: bytes) -> int:
    with atomic_output(path) as temp:
        size = temp.write_bytes(data)
    return size

# text

def encode_text(text: str, name: str) -> bytes:
    with validation.trycatch(UnicodeEncodeError, texts.FILES_INVALID_UTF8(name)): return text.encode('utf-8')

def read_text(path: types.FilePath) -> str:
    with open(path, encoding = 'utf-8') as file:
        with validation.trycatch(UnicodeDecodeError, texts.FILES_INVALID_UTF8(path), True):
            return file.read()

def write_text(path: types.FilePath, text: str, exclusive: bool = False) -> str:
    with atomic_output(path, exclusive = exclusive) as temp:
        temp.write_text(text, encoding = 'utf-8')
    return text

# jsons

def read_json(path: types.FilePath) -> Any:
    with open(path, encoding = 'utf-8') as file:
        with validation.trycatch((ValueError, RecursionError), texts.FILES_INVALID_JSON(path), True):
            return json.load(file)

def nullify(obj: Any) -> Any:
    '''NaN and infinity become None, since JSON cannot hold them.'''
    if isinstance(obj, float): return obj if math.isfinite(obj) else None
    if isinstance(obj, dict): return {key: nullify(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)): return [nullify(value) for value in obj]
    return obj

def write_json(path: types.FilePath, obj: Any, exclusive: bool = False) -> Any:
    write_text(path, json.dumps(nullify(obj), indent = 4) + '\n', exclusive)
    return obj

def jsonl(row: Any) -> str: return json.dumps(nullify(row)) + '\n'

def write_jsonl(path: types.FilePath, rows: list[Any]) -> None:
    write_text(path, ''.join(map(jsonl, rows)))

def append_jsonl(path: types.FilePath, row: Any) -> Any:
    with open(path, 'a+b') as file:
        # a stopped process can leave half a line, which this row must not run on from
        if file.tell():
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b'\n': file.write(b'\n')

        file.write(jsonl(row).encode())

    return row

# folders

def wipe(path: types.FilePath, keep_dirs: bool = True) -> None:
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

def read_jsonl(path: types.FilePath) -> list[dict[str, Any]]:
    '''The rows of a log, without any line a stopped process left half written. A missing log has none.'''
    if not Path(path).is_file(): return []
    rows = []

    for line in Path(path).read_text(encoding = 'utf-8', errors = 'replace').splitlines():
        try: row = json.loads(line)
        except ValueError: continue
        if isinstance(row, dict): rows.append(row)

    return rows
