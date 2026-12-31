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
    sources: dict[str, str] = dataclasses.field(default_factory = dict)  # a hash of each block's and loss's code

    members: tuple[Path, ...] = ()  # the runs averaged into this row, when it stands for several seeds
    spread: dict[str, float] = dataclasses.field(default_factory = dict)  # their standard deviations, by column

    @property
    def count(self) -> int: return len(self.members) or 1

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

        run.sources = manifest.get('environment', {}).get('sources', {})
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

def by_seed(runs: list[Run]) -> list[Run]:
    '''One row for each set of runs that differ only in seed, holding the mean and spread of their scores.'''
    groups: dict[str, list[Run]] = {}

    for run in runs:
        if run.eval is None: continue

        # settings, step, status and data must all match
        settings = {name: value for name, value in run.settings.items() if name != 'seed'}
        key = repr((settings, run.step, run.status, run.eval.on, run.dev and run.dev.on))
        groups.setdefault(key, []).append(run)

    rows = []
    for group in groups.values():
        first = group[0]
        values = {
            'bpb': [run.eval.bpb for run in group],
            'best': [run.best for run in group],
            'dev': [run.dev.bpb for run in group if run.dev]
        }

        means = {name: statistics.fmean(each) for name, each in values.items() if each}
        speeds = [run.speed for run in group if run.speed]

        rows.append(dataclasses.replace(
            first,
            name = first.name if len(group) == 1 else f'{first.name} +{len(group) - 1}',
            speed = statistics.median(speeds) if speeds else None,
            eval = Score(means['bpb'], first.eval.on), best = means['best'],
            dev = first.dev and Score(means['dev'], first.dev.on),
            settings = {name: value for name, value in first.settings.items() if name != 'seed'},
            members = tuple(run.folder for run in group),
            spread = {name: statistics.stdev(each) for name, each in values.items() if len(each) > 1 and all(map(math.isfinite, each))}
        ))

    return rows + [run for run in runs if run.eval is None]  # nothing to average, but still a run

# history

def history(run: Run) -> dict[str, list[float]]:
    '''The mean training loss of each log interval and every eval score, in the order they happened.'''
    return {
        'loss': [number(row.get('loss_mean')) for row in files.read_jsonl(run.folder / 'loss.jsonl')],
        'bpb': [number(row.get('full', {}).get('bpb')) for row in files.read_jsonl(run.folder / 'eval.jsonl')]
    }

def latest_sample(run: Run) -> tuple[int, bytes] | None:
    rows = files.read_jsonl(run.folder / 'samples.jsonl')
    if not rows or not isinstance(rows[-1].get('path'), str): return None

    path = Path(rows[-1]['path'])
    if not path.is_file(): path = run.folder / 'samples' / path.parent.name / path.name  # the workspace moved
    if not path.is_file(): return None

    return rows[-1].get('opt_step'), path.read_bytes()

def by_setting(runs: list[Run]) -> list[tuple[str, list[tuple[Any, float, int]]]]:
    '''The mean dev score at each value of each varied setting, where some value was tried more than once.'''
    summary = []

    for name in differing(runs):
        if name == 'seed': continue
        scores: dict[str, tuple[Any, list[float]]] = {}

        for run in runs:
            if run.dev is None or not math.isfinite(run.dev.bpb): continue
            value = run.settings.get(name)
            scores.setdefault(repr(value), (value, []))[1].append(run.dev.bpb)

        if any(len(each) > 1 for _, each in scores.values()):
            means = [(value, statistics.fmean(each), len(each)) for value, each in scores.values()]
            summary.append((name, sorted(means, key = lambda mean: mean[1])))

    return summary

def changed_code(runs: list[Run], base: Run | None = None) -> dict[Path, list[str]]:
    '''The blocks and losses of each run whose code is not the code most runs, or the baseline, used.'''
    usual = {}
    for name in dict.fromkeys(name for run in runs for name in run.sources):
        usual[name] = Counter(run.sources[name] for run in runs if name in run.sources).most_common(1)[0][0]

    if base is not None: usual.update(base.sources)

    changed = {run.folder: [name for name, value in run.sources.items() if value != usual.get(name, value)] for run in runs}
    return {folder: names for folder, names in changed.items() if names}
