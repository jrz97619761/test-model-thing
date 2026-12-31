from __future__ import annotations

from tmt.runtime import runtime

from tmt.util import validation, files, configs, environment
from tmt.util.base import types, errors

import dataclasses
import json
import math
import os
import statistics
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

# records

class Score(NamedTuple):
    bpb: float      # NaN once the model has diverged
    on: str         # the data identity it was measured on, since other scores do not compare

class Origin(NamedTuple):
    '''What a run came from besides its settings. Only runs alike in all of it repeat each other.'''
    lineage: str            # the data, code and length of each stretch of training behind the checkpoint
    tokenizer: str | None   # a hash of the merges, or None for bytes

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
    origin: Origin | None = None  # None when the manifest does not say

    members: tuple[Path, ...] = ()  # the runs averaged into this row, when it stands for several seeds
    seeds: int = 1  # how many different seeds those runs were built with
    spread: dict[str, float] = dataclasses.field(default_factory = dict)  # the standard deviations over seeds, by column

    @property
    def checkpoint(self) -> Path: return self.folder.parent.parent / f'{self.folder.name}.safetensors'

def number(value: Any) -> float:
    return math.nan if value is None else float(value)  # logs hold NaN as null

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

    record = files.read_json(sweep / 'sweep.json')
    if 'environment' not in record: return {}  # no hashes, so the dev data is unknown

    dev = record['data']['dev']
    on = environment.data_identity(dev['files'], record['environment']['data'], dev['max_bytes'])
    scores = {}

    for row in files.read_jsonl(sweep / 'results.jsonl'):
        checkpoint = Path(row['run']['checkpoint'])
        scores[checkpoint.parent.name, checkpoint.name] = Score(number(row['eval']['full']['bpb']), on)

    return scores

def origin(manifest: dict[str, Any]) -> Origin | None:
    training = manifest['training']
    if training.get('init_seed') is None or training.get('lineage') is None or 'tokenizer' not in manifest: return None
    validation.seed(training['init_seed'])

    segments, reached = [], 0
    for segment in training['lineage']:
        # a time limit stops each repeat at its own step, so what was asked of it is compared instead
        segments.append((segment['data'], segment['sources'], segment.get('asked') or segment['end'] - reached))
        reached = segment['end']

    return Origin(json.dumps(segments, sort_keys = True), manifest['tokenizer'])

def load(folder: Path) -> Run:
    run = Run(folder, 'unreadable')

    try:
        manifest = runtime.read_manifest(run.checkpoint)

        run.step = manifest['progress']['opt']['current']
        run.params = manifest.get('param_count')
        run.settings = {**configs.flatten_settings(manifest['model']), 'seed': manifest['training'].get('init_seed')}

        run.sources = manifest.get('environment', {}).get('sources', {})
        run.origin = origin(manifest)
        rows = files.read_jsonl(folder / 'eval.jsonl')

        # a score logged without its data cannot be compared with any other
        if rows and 'data' in rows[-1]:
            latest = rows[-1]
            run.eval = Score(number(latest['full']['bpb']), latest['data'])

            # a resume can change the eval data or byte budget
            alike = [number(row['full']['bpb']) for row in rows if row.get('data') == latest['data']]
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

def reference(scores: Iterable[Score | None]) -> str | None:
    counts = Counter(score.on for score in scores if score is not None)
    return counts.most_common(1)[0][0] if counts else None

def differing(runs: list[Run]) -> list[str]:
    settings = [run.settings for run in runs if run.settings]
    names = dict.fromkeys(name for each in settings for name in each)

    return [name for name in names if len({repr(each.get(name)) for each in settings}) > 1]

def weighted(runs: list[Run]) -> list[Run]:
    '''Each row once for every run it stands for, so that a merged row counts as all of them.'''
    return [run for run in runs for _ in run.members or (run.folder, )]

def by_seed(runs: list[Run]) -> list[Run]:
    '''One row for each set of runs that differ only in seed, holding the mean and spread of their scores over seeds.'''
    groups: dict[str | Path, list[Run]] = {}

    for run in runs:
        if run.eval is None: continue
        key: str | Path = run.folder  # a run of unknown origin is not known to repeat any other

        if run.origin is not None:
            settings = sorted((name, value) for name, value in run.settings.items() if name != 'seed')
            key = repr((settings, run.origin, run.status, run.eval.on, run.dev and run.dev.on))

        groups.setdefault(key, []).append(run)

    rows = []
    for group in groups.values():
        first = group[0]
        seeds: dict[Any, list[Run]] = {}
        for run in group: seeds.setdefault(run.settings.get('seed'), []).append(run)

        # repeats of one seed are averaged first, so that running it twice does not count it twice
        def over_seeds(score: Callable[[Run], float]) -> list[float]:
            return [statistics.fmean(map(score, repeats)) for repeats in seeds.values()]

        values = {'bpb': over_seeds(lambda run: run.eval.bpb), 'best': over_seeds(lambda run: run.best)}
        if first.dev: values['dev'] = over_seeds(lambda run: run.dev.bpb)

        means = {name: statistics.fmean(each) for name, each in values.items()}
        speeds = [run.speed for run in group if run.speed]
        steps = [run.step for run in group]  # these differ under a time limit

        rows.append(dataclasses.replace(
            first,
            name = first.name if len(group) == 1 else f'{first.name} +{len(group) - 1}',
            step = first.step if len(set(steps)) == 1 else round(statistics.fmean(steps)),
            speed = statistics.median(speeds) if speeds else None,
            eval = Score(means['bpb'], first.eval.on), best = means['best'],
            dev = first.dev and Score(means['dev'], first.dev.on),
            settings = {name: value for name, value in first.settings.items() if name != 'seed'},
            members = tuple(run.folder for run in group), seeds = len(seeds),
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
        usual[name] = Counter(run.sources[name] for run in weighted(runs) if name in run.sources).most_common(1)[0][0]

    if base is not None: usual.update(base.sources)

    changed = {run.folder: [name for name, value in run.sources.items() if value != usual.get(name, value)] for run in runs}
    return {folder: names for folder, names in changed.items() if names}
