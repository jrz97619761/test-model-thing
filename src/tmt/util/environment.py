'''What a run was made with, so an old result can be traced back to its code and data.'''
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import platform
import shlex
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from tmt.util.base import types

# the installed code

def git(url: str, *args: str) -> str | None:
    '''The output of a git command run in the folder at a file URL, or None if it failed.'''
    command = ['git', '-C', url2pathname(urlparse(url).path), *args]

    try: result = subprocess.run(command, stdout = subprocess.PIPE, stderr = subprocess.DEVNULL, text = True)
    except OSError: return None

    return result.stdout if result.returncode == 0 else None

def checkout_commit(url: str) -> str | None:
    '''Return the commit of the git checkout whose top folder is at a file URL, if there is one.'''
    output = git(url, 'rev-parse', '--show-prefix', '--verify', 'HEAD')
    if output is None: return None

    # A folder that only sits inside some other repository has a prefix, and that repository's
    # commit says nothing about tmt.
    prefix, commit = output.split('\n')[:2]
    return None if prefix else commit

def installed() -> tuple[str, str | None, str | None]:
    '''tmt's version, the commit it came from, and the checkout it runs from when the install is editable.'''
    from importlib.metadata import distribution

    dist = distribution('test-model-thing')
    source = json.loads(dist.read_text('direct_url.json') or '{}')

    # pip records a commit only for an install from a git URL. An editable install runs the
    # checkout's own code, so git can name the commit. Any other folder install is a copy, and
    # the folder may have moved on since.
    commit = source.get('vcs_info', {}).get('commit_id')
    checkout = None

    if commit is None and source.get('dir_info', {}).get('editable'):
        commit = checkout_commit(source['url'])
        if commit: checkout = source['url']

    return dist.version, commit, checkout

def version() -> str:
    number, commit, _ = installed()
    return f'tmt {number}, commit {commit or "unknown"}'

@functools.cache
def code() -> dict[str, Any]:
    from importlib import metadata
    import mlx.core as mx

    try: number, commit, checkout = installed()
    except metadata.PackageNotFoundError: number = commit = checkout = None

    try: mlx = metadata.version('mlx')
    except metadata.PackageNotFoundError: mlx = None

    changes = git(checkout, 'status', '--porcelain') if checkout else None

    return {
        'tmt': number, 'commit': commit, 'dirty': None if changes is None else bool(changes.strip()),
        'python': platform.python_version(), 'mlx': mlx, 'device': str(mx.default_device())
    }

# hashes

@functools.cache
def source_hash(cls: type) -> str:
    try: return f'sha256:{hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()}'
    except (OSError, TypeError): return 'unknown'

@functools.cache
def file_hash(path: str, size: int, modified: int) -> str:
    with open(path, 'rb') as file: return hashlib.file_digest(file, 'sha256').hexdigest()

def data_hashes(paths: Iterable[types.FilePath]) -> dict[str, dict[str, Any]]:
    hashes = {}

    for path in paths:
        stat = Path(path).stat()
        hashes[str(path)] = {'bytes': stat.st_size, 'sha256': file_hash(str(path), stat.st_size, stat.st_mtime_ns)}

    return hashes

# data identity

def data_identity(paths: list[str], hashes: dict[str, Any], max_bytes: int | None = None) -> str:
    '''One name for data and byte budget: a moved copy keeps it and a rewritten file changes it.'''
    described = json.dumps([[hashes[path]['sha256'] for path in paths], max_bytes])
    return f'sha256:{hashlib.sha256(described.encode()).hexdigest()}'

# a run

def record(classes: dict[str, type], paths: Iterable[types.FilePath]) -> dict[str, Any]:
    '''The code, command line, blocks and data behind a result. `classes` are the blocks and loss it used.'''
    program = Path(sys.argv[0]).name if sys.argv else ''

    return {
        **code(),
        'command': shlex.join(['tmt' if program == '__main__.py' else program, *sys.argv[1:]]),
        'sources': {name: source_hash(cls) for name, cls in classes.items()},
        'data': data_hashes(paths)
    }
