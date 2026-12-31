'''What a run was made with, so an old result can be traced back to its code and data.'''
from __future__ import annotations

import functools
import json
import platform
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

from tmt.util.base import types

# subprocess, urllib and hashlib are imported where they are used, so that --help does not pay for them

# the command line to record. Only the tmt command sets it, since a library caller's own may hold anything
command: list[str] | None = None

# the installed code

def git(url: str, *args: str) -> str | None:
    '''The output of a git command run in the folder at a file URL, or None if it failed.'''
    import subprocess
    from urllib.parse import urlparse
    from urllib.request import url2pathname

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

class Installed(NamedTuple):
    version: str
    commit: str | None
    checkout: str | None    # the folder it runs from, when the install is editable

def installed() -> Installed:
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

    return Installed(dist.version, commit, checkout)

def version() -> str:
    found = installed()
    return f'tmt {found.version}, commit {found.commit or "unknown"}'

@functools.cache
def code() -> dict[str, Any]:
    from importlib import metadata
    import mlx.core as mx

    try: found = installed()
    except metadata.PackageNotFoundError: found = Installed(None, None, None)

    try: mlx = metadata.version('mlx')
    except metadata.PackageNotFoundError: mlx = None

    changes = git(found.checkout, 'status', '--porcelain') if found.checkout else None

    return {
        'tmt': found.version, 'commit': found.commit, 'dirty': None if changes is None else bool(changes.strip()),
        'python': platform.python_version(), 'mlx': mlx, 'device': str(mx.default_device())
    }

# hashes

@functools.cache
def source_hash(cls: type) -> str:
    import hashlib
    import inspect

    try: return f'sha256:{hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()}'
    except (OSError, TypeError): return 'unknown'

@functools.cache
def file_hash(path: str, size: int, modified: int) -> str:
    import hashlib
    with open(path, 'rb') as file: return hashlib.file_digest(file, 'sha256').hexdigest()

def data_hashes(paths: Iterable[types.FilePath]) -> dict[str, dict[str, Any]]:
    hashes = {}

    for path in paths:
        stat = Path(path).stat()
        hashes[str(path)] = {'bytes': stat.st_size, 'sha256': file_hash(str(path), stat.st_size, stat.st_mtime_ns)}

    return hashes

def content_hash(path: types.FilePath) -> str: return data_hashes([path])[str(path)]['sha256']

# data identity

def data_identity(paths: list[str], hashes: dict[str, Any], max_bytes: int | None = None) -> str:
    '''One name for data and byte budget: a moved copy keeps it and a rewritten file changes it.'''
    import hashlib
    described = json.dumps([[hashes[path]['sha256'] for path in paths], max_bytes])
    return f'sha256:{hashlib.sha256(described.encode()).hexdigest()}'

# a run

def record(classes: dict[str, type], paths: Iterable[types.FilePath]) -> dict[str, Any]:
    '''The code, command line, blocks and data behind a result. `classes` are the blocks and loss it used.'''
    return {
        **code(),
        'command': None if command is None else shlex.join(command),
        'sources': {name: source_hash(cls) for name, cls in classes.items()},
        'data': data_hashes(paths)
    }
