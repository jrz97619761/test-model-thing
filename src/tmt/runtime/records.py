'''What a run or a sweep records beside its checkpoints, read back. Nothing here loads mlx.'''
from __future__ import annotations

from tmt.util import validation, files, configs, environment
from tmt.util.base import types

import sys
import typing
from pathlib import Path
from typing import Any, NamedTuple

# runs

def manifest_dir(path: types.FilePath) -> Path:
    path = Path(path)
    return path.parent / 'manifest' / path.name.removesuffix('.safetensors')

def manifest_path(path: types.FilePath) -> Path: return manifest_dir(path) / 'manifest.json'

def read_manifest(path: types.FilePath) -> dict[str, Any] | None:
    manifest = manifest_path(path)
    if not manifest.is_file(): return None

    data = files.read_json(manifest)
    validation.Mapping(data, 'manifest')
    for key in ('run', 'training', 'progress'): validation.Mapping(data.get(key), f'manifest.{key}')

    return data

def best_path(path: types.FilePath) -> Path:
    path = Path(path)
    return path.with_name(f'{path.stem}.best.safetensors')

def kept_by(path: types.FilePath) -> Path | None:
    '''The checkpoint whose --keep-best a <name>.best file is named after, if that run has a manifest.'''
    path = Path(path)
    if not path.stem.endswith('.best'): return None

    owner = path.with_name(f'{path.stem.removesuffix('.best')}.safetensors')
    return owner if manifest_path(owner).is_file() else None

def settings_source(path: types.FilePath) -> Path | None:
    '''The checkpoint whose manifest describes this one: itself, or for a kept best without one, its owner.'''
    return Path(path) if manifest_path(path).is_file() else kept_by(path)

class RecordedData(NamedTuple):
    files: list[str]
    hashes: set[str]    # of their contents, which still tell them once the workspace has moved or been copied

def recorded_data(path: types.FilePath) -> RecordedData:
    '''The data of the checkpoint's last run.'''
    if (source := settings_source(path)) is None: return RecordedData([], set())

    with validation.from_file(manifest_path(source)):
        manifest = read_manifest(source)
        data = manifest.get('data', {})
        validation.Mapping(data, 'manifest.data')

        for role, entry in data.items():
            validation.Mapping(entry, f'manifest.data.{role}')
            for file in validation.Value(entry.get('files'), f'manifest.data.{role}.files').instance(list).value:
                validation.String(file, f'manifest.data.{role}.files')

        made = manifest.get('environment', {})
        validation.Mapping(made, 'manifest.environment')
        hashed = made.get('data', {})
        validation.Mapping(hashed, 'manifest.environment.data')

        for entry in hashed.values():
            validation.Mapping(entry, 'manifest.environment.data')
            validation.String(entry.get('sha256'), 'manifest.environment.data.sha256')

        return RecordedData(
            [file for entry in data.values() for file in entry['files']], {entry['sha256'] for entry in hashed.values()}
        )

# the settings a resume takes over

def recorded_reporting(record: dict[str, Any], name: str) -> dict[str, Any]:
    settings = {}

    for option, key, cls in (('intervals', 'intervals', configs.Intervals), ('sample', 'sampling', configs.Sampling)):
        if (values := record.get(key)) is None: continue

        validation.Mapping(values, f'{name}.{key}').keys(cls._fields)
        for field, tp in typing.get_type_hints(cls).items(): validation.Value(values[field], f'{name}.{key}.{field}').instance(tp)
        settings[option] = cls(**values)

    return settings

def recorded_settings(path: types.FilePath) -> dict[str, Any]:
    '''The data and reporting settings of the checkpoint's last run, named as train resume names them.'''
    if (source := settings_source(path)) is None: return {}

    with validation.from_file(manifest_path(source)):
        return manifest_settings(read_manifest(source), keep_best = source == Path(path))

def manifest_settings(manifest: dict[str, Any], keep_best: bool) -> dict[str, Any]:
    settings = {}
    if keep_best and manifest['training'].get('keep_best'): settings['keep_best'] = True

    if (data := manifest.get('data')) is not None:
        validation.Mapping(data, 'manifest.data')
        for name, role in (('data', 'train'), ('eval_data', 'eval')):
            entry = validation.Mapping(data.get(role), f'manifest.data.{role}').value
            settings[name] = validation.String(entry.get('glob'), f'manifest.data.{role}.glob').value

        budget = data['eval'].get('max_bytes')
        validation.Number(budget, 'manifest.data.eval.max_bytes').integer()
        if budget > 0: settings['length'] = budget  # a library run can read whole files, which no --length says

    return {**settings, **recorded_reporting(manifest, 'manifest')}

# kept best

def read_best(path: types.FilePath) -> dict[str, Any] | None:
    record = manifest_dir(path) / 'best.json'
    if not record.is_file(): return None

    with validation.from_file(record):
        best = files.read_json(record)
        validation.Mapping(best, 'best.json')
        # bounded, so that a number too large for a float is refused here rather than fail where it is printed
        validation.Number(best.get('bpb'), 'best.json bpb').at_least(0).at_most(sys.float_info.max)
        validation.Number(best.get('opt_step'), 'best.json opt_step').integer()

    return best

def kept_record(owner: Path) -> dict[str, Any] | None:
    '''The record of the best a checkpoint kept, if its .best file still holds the weights it describes.'''
    best, path = read_best(owner), best_path(owner)
    if best is None or not path.is_file() or best.get('sha256') != environment.content_hash(path): return None

    return best

# sweeps

class SweepRows(NamedTuple):
    rows: list[dict[str, Any]]
    damaged: int    # lines that are JSON objects but no sweep result

def read_sweep(output: Path) -> dict[str, Any] | None:
    '''A sweep's record with the values a reader uses checked, or None if an older tmt made it.'''
    with validation.from_file(output / 'sweep.json'):
        recorded = files.read_json(output / 'sweep.json')
        validation.Mapping(recorded, 'sweep.json')
        for key in ('model', 'training', 'data'): validation.Mapping(recorded.get(key), f'sweep.json {key}')

        if 'name' not in recorded or 'environment' not in recorded: return None
        check_sweep_contents(recorded)

    return recorded

def check_sweep_contents(recorded: dict[str, Any]) -> None:
    '''The nested values, each checked so that a damaged one is named rather than crashed on.'''
    custom = recorded['model'].get('custom', [])
    validation.Value(custom, 'sweep.json model.custom').instance(list)

    for entry in custom:
        validation.Mapping(entry, 'sweep.json model.custom')
        validation.String(entry.get('type'), 'sweep.json model.custom.type')
        validation.Mapping(entry.get('data'), 'sweep.json model.custom.data')

    made = recorded['environment']
    validation.Mapping(made, 'sweep.json environment')
    for key in ('data', 'sources'): validation.Mapping(made.get(key), f'sweep.json environment.{key}')

    for role in ('train', 'eval', 'dev'):
        entry = validation.Mapping(recorded['data'].get(role), f'sweep.json data.{role}').value

        for path in validation.Value(entry.get('files'), f'sweep.json data.{role}.files').instance(list).value:
            validation.String(path, f'sweep.json data.{role}.files')
            hashed = validation.Mapping(made['data'].get(path), f'sweep.json environment.data.{path}').value
            validation.String(hashed.get('sha256'), f'sweep.json environment.data.{path}.sha256')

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

# runs and sweeps

def recorded_identity(record: dict[str, Any], role: str, budget: bool = True) -> str:
    '''The identity of the data a manifest or sweep record names for a role, with its byte budget unless told otherwise.'''
    data = record['data'][role]
    return environment.data_identity(data['files'], record['environment']['data'], data['max_bytes'] if budget else None)

def error_record(kind: str, message: str) -> dict[str, str] | None:
    return {'type': kind, 'msg': message} if kind else None
