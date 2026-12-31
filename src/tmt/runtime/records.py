'''What a run or a sweep records beside its checkpoints, read back. Nothing here loads mlx.'''
from __future__ import annotations

from tmt.util import validation, files, environment
from tmt.util.base import types

import sys
from pathlib import Path
from typing import Any, NamedTuple

# runs

def manifest_dir(path: types.FilePath) -> Path:
    path = Path(path)
    return path.parent / 'manifest' / path.name.removesuffix('.safetensors')

def read_manifest(path: types.FilePath) -> dict[str, Any] | None:
    manifest = manifest_dir(path) / 'manifest.json'
    if not manifest.is_file(): return None

    data = files.read_json(manifest)
    validation.instance(data, dict, 'manifest')
    for key in ('run', 'training', 'progress'): validation.instance(data.get(key), dict, f'manifest.{key}')

    return data

def best_path(path: types.FilePath) -> Path:
    path = Path(path)
    return path.with_name(f'{path.stem}.best.safetensors')

def kept_by(path: types.FilePath) -> Path | None:
    '''The checkpoint whose --keep-best a <name>.best file is named after, if that run has a manifest.'''
    path = Path(path)
    if not path.stem.endswith('.best'): return None

    owner = path.with_name(f'{path.stem.removesuffix('.best')}.safetensors')
    return owner if (manifest_dir(owner) / 'manifest.json').is_file() else None

def settings_source(path: types.FilePath) -> Path | None:
    '''The checkpoint whose manifest describes this one: itself, or for a kept best without one, its owner.'''
    return Path(path) if (manifest_dir(path) / 'manifest.json').is_file() else kept_by(path)

class RecordedData(NamedTuple):
    files: list[str]
    hashes: set[str]    # of their contents, which still tell them once the workspace has moved or been copied

def recorded_data(path: types.FilePath) -> RecordedData:
    '''The data of the checkpoint's last run.'''
    if (source := settings_source(path)) is None: return RecordedData([], set())

    with validation.from_file(manifest_dir(source) / 'manifest.json'):
        manifest = read_manifest(source)
        data = manifest.get('data', {})
        validation.instance(data, dict, 'manifest.data')

        for role, entry in data.items():
            validation.instance(entry, dict, f'manifest.data.{role}')
            validation.instance(entry.get('files'), list, f'manifest.data.{role}.files')
            for file in entry['files']: validation.instance(file, str, f'manifest.data.{role}.files')

        made = manifest.get('environment', {})
        validation.instance(made, dict, 'manifest.environment')
        hashed = made.get('data', {})
        validation.instance(hashed, dict, 'manifest.environment.data')

        for entry in hashed.values():
            validation.instance(entry, dict, 'manifest.environment.data')
            validation.instance(entry.get('sha256'), str, 'manifest.environment.data.sha256')

        return RecordedData(
            [file for entry in data.values() for file in entry['files']], {entry['sha256'] for entry in hashed.values()}
        )

# kept best

def read_best(path: types.FilePath) -> dict[str, Any] | None:
    record = manifest_dir(path) / 'best.json'
    if not record.is_file(): return None

    with validation.from_file(record):
        best = files.read_json(record)
        validation.instance(best, dict, 'best.json')
        # bounded, so that a number too large for a float is refused here rather than fail where it is printed
        validation.bounded(best.get('bpb'), 'ge', 0, 'best.json bpb')
        validation.bounded(best['bpb'], 'le', sys.float_info.max, 'best.json bpb')
        validation.number(best.get('opt_step'), 'best.json opt_step', floats = False)

    return best

def kept_record(owner: Path) -> dict[str, Any] | None:
    '''The record of the best a checkpoint kept, if its .best file still holds the weights it describes.'''
    best, path = read_best(owner), best_path(owner)
    if best is None or not path.is_file() or best.get('sha256') != environment.data_hashes([path])[str(path)]['sha256']: return None

    return best

# sweeps

class SweepRows(NamedTuple):
    rows: list[dict[str, Any]]
    damaged: int    # lines that are JSON objects but no sweep result

def read_sweep(output: Path) -> dict[str, Any] | None:
    '''A sweep's record with the values a reader uses checked, or None if an older tmt made it.'''
    with validation.from_file(output / 'sweep.json'):
        recorded = files.read_json(output / 'sweep.json')
        validation.instance(recorded, dict, 'sweep.json')
        for key in ('model', 'training', 'data'): validation.instance(recorded.get(key), dict, f'sweep.json {key}')

        if 'name' not in recorded or 'environment' not in recorded: return None
        check_sweep_contents(recorded)

    return recorded

def check_sweep_contents(recorded: dict[str, Any]) -> None:
    '''The nested values, each checked so that a damaged one is named rather than crashed on.'''
    custom = recorded['model'].get('custom', [])
    validation.instance(custom, list, 'sweep.json model.custom')

    for entry in custom:
        validation.instance(entry, dict, 'sweep.json model.custom')
        validation.instance(entry.get('type'), str, 'sweep.json model.custom.type')
        validation.instance(entry.get('data'), dict, 'sweep.json model.custom.data')

    made = recorded['environment']
    validation.instance(made, dict, 'sweep.json environment')
    for key in ('data', 'sources'): validation.instance(made.get(key), dict, f'sweep.json environment.{key}')

    for role in ('train', 'eval', 'dev'):
        validation.instance(recorded['data'].get(role), dict, f'sweep.json data.{role}')
        validation.instance(recorded['data'][role].get('files'), list, f'sweep.json data.{role}.files')

        for path in recorded['data'][role]['files']:
            validation.instance(path, str, f'sweep.json data.{role}.files')
            validation.instance(made['data'].get(path), dict, f'sweep.json environment.data.{path}')
            validation.instance(made['data'][path].get('sha256'), str, f'sweep.json environment.data.{path}.sha256')

def is_result(row: dict[str, Any]) -> bool:
    return (
        isinstance(run := row.get('run'), dict) and isinstance(run.get('index'), int) and run['index'] > 0
        and isinstance(row.get('training'), dict) and 'model' in row
        and isinstance(score := row.get('eval'), dict) and isinstance(score.get('full'), dict)
        and isinstance(score['full'].get('bpb', ''), float | int | None)
    )

def read_results(output: Path) -> SweepRows:
    rows = files.read_jsonl(output / 'results.jsonl')
    sound = [row for row in rows if is_result(row)]

    return SweepRows(sound, len(rows) - len(sound))
