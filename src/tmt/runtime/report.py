from __future__ import annotations

from tmt.runtime import runtime

from tmt.util import validation, files
from tmt.util.base import types, errors

import dataclasses
import math
import os
import statistics
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

# records

class Score(NamedTuple):
    bpb: float      # NaN once the model has diverged
    on: tuple       # the files and byte budget it was measured on, since other scores do not compare

@dataclasses.dataclass
class Run:
    folder: Path    # the run's manifest folder
    status: str
    name: str = ''

    step: int | None = None
    params: int | None = None
    speed: float | None = None

    eval: Score | None = None
    best: float | None = None
    dev: Score | None = None

    settings: dict[str, Any] = dataclasses.field(default_factory = dict)

    @property
    def checkpoint(self) -> Path: return self.folder.parent.parent / f'{self.folder.name}.safetensors'

def number(value: Any) -> float:
    return math.nan if value is None else float(value)  # logs hold NaN as null

def flatten_settings(model: dict[str, Any]) -> dict[str, Any]:
    '''A config as dotted paths, the names --set and sweep grids use.'''
    flat = {}

    def walk(node: dict[str, Any], path: str) -> None:
        for key, value in node.items():
            if isinstance(value, dict): walk(value, f'{path}{key}.')
            else: flat[path + key] = value

    walk({key: value for key, value in model.items() if key != 'custom'}, '')
    for entry in model.get('custom', []): walk(entry['data'], f'custom.{entry['type']}.')

    return flat

# loading

def find(paths: Iterable[types.FilePath]) -> list[Path]:
    '''The manifest folder of every run under each path, or of each checkpoint given.'''
    found = {}

    for path in map(Path, paths):
        validation.path_exists(path)

        if path.is_file(): folders = [runtime.manifest_dir(path)]
        else: folders = sorted(manifest.parent for manifest in path.rglob('manifest/*/manifest.json'))

        for folder in folders:
            if (folder / 'manifest.json').is_file(): found.setdefault(folder.resolve(), folder)

    return list(found.values())

def sweep_scores(sweep: Path) -> dict[tuple[str, str], Score]:
    '''Dev scores a sweep folder recorded, by run folder and checkpoint name, so a moved sweep still matches.'''
    if not (sweep / 'sweep.json').is_file(): return {}

    dev = files.read_json(sweep / 'sweep.json')['data']['dev']
    on = (tuple(dev['files']), dev['max_bytes'])
    scores = {}

    for row in files.read_jsonl(sweep / 'results.jsonl'):
        checkpoint = Path(row['run']['checkpoint'])
        scores[checkpoint.parent.name, checkpoint.name] = Score(number(row['eval']['full']['bpb']), on)

    return scores

def load(folder: Path) -> Run:
    run = Run(folder, 'unreadable')

    try:
        manifest = runtime.read_manifest(run.checkpoint)

        run.step = manifest['progress']['opt']['current']
        run.params = manifest.get('param_count')
        run.settings = {**flatten_settings(manifest['model']), 'seed': manifest['training']['seed']}

        held = manifest['data']['eval']
        scores = [row['full'] for row in files.read_jsonl(folder / 'eval.jsonl')]
        if scores:
            latest = scores[-1]
            run.eval = Score(number(latest['bpb']), (tuple(held['files']), held['max_bytes']))

            # a resume can change the byte budget, so only scores over as many bytes are compared
            alike = [number(score['bpb']) for score in scores if score['scored_bytes'] == latest['scored_bytes']]
            run.best = min((score for score in alike if math.isfinite(score)), default = math.nan)

        speeds = [row['updates_per_sec'] for row in files.read_jsonl(folder / 'loss.jsonl')]
        if speeds: run.speed = statistics.median(speeds)

        run.dev = sweep_scores(run.checkpoint.parent.parent).get((run.checkpoint.parent.name, run.checkpoint.name))
        run.status = manifest['run']['status']

    # one damaged run should not hide the others
    except (errors.TMTError, OSError, KeyError, TypeError, ValueError, AttributeError): run.status = 'unreadable'

    return run

def collect(paths: Iterable[types.FilePath]) -> list[Run]:
    runs = [load(folder) for folder in find(paths)]
    shared = Counter(run.folder.parent.parent for run in runs)

    for run in runs:
        folder = run.folder.parent.parent
        run.name = os.path.relpath(run.checkpoint if shared[folder] > 1 else folder).removesuffix('.safetensors')

    return runs

# comparing

SORTS: dict[str, tuple] = {
    'run': lambda run: run.name,
    'step': lambda run: run.step,
    'params': lambda run: run.params,
    'bpb': lambda run: run.eval and run.eval.bpb,
    'best': lambda run: run.best,
    'dev': lambda run: run.dev and run.dev.bpb,
    'speed': lambda run: run.speed and -run.speed,  # fastest first
}

def ordered(runs: list[Run], key: str) -> list[Run]:
    '''Lowest first, with runs that have no value, or NaN, at the end.'''

    def rank(run: Run) -> tuple:
        value = SORTS[key](run)
        missing = value is None or (isinstance(value, float) and math.isnan(value))

        return (missing, 0 if missing else value, run.name)

    return sorted(runs, key = rank)

def reference(scores: Iterable[Score | None]) -> tuple | None:
    '''The data most of the scores were measured on.'''
    counts = Counter(score.on for score in scores if score is not None)
    return counts.most_common(1)[0][0] if counts else None

def differing(runs: list[Run]) -> list[str]:
    '''Settings that are not the same in every readable run.'''
    settings = [run.settings for run in runs if run.settings]
    names = dict.fromkeys(name for each in settings for name in each)

    return [name for name in names if len({repr(each.get(name)) for each in settings}) > 1]
