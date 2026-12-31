from __future__ import annotations

from tmt.runtime import records

from tmt.util import validation, files, configs, environment
from tmt.util.base import types, errors, texts

import dataclasses
import json
import math
import os
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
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

class Sample(NamedTuple):
    opt_step: int
    path: Path

@dataclasses.dataclass
class Run:
    folder: Path    # the run's manifest folder
    status: str
    name: str = ''

    step: int | None = None
    params: int | None = None
    speed: float | None = None

    eval: Score | None = None
    best: Score | None = None
    dev: Score | None = None

    settings: dict[str, Any] = dataclasses.field(default_factory = dict)
    sources: dict[str, str] = dataclasses.field(default_factory = dict)  # a hash of each block's and loss's code
    origin: Origin | None = None  # None when the manifest does not say

    members: tuple[Path, ...] = ()  # the runs averaged into this row, when it stands for several seeds
    seeds: int = 1  # how many different seeds those runs were built with
    spread: dict[str, float] = dataclasses.field(default_factory = dict)  # the standard deviations over seeds, by column

    history: dict[str, list[float]] = dataclasses.field(default_factory = dict)  # by column, oldest first
    sample: Sample | None = None  # the latest training sample

    @property
    def checkpoint(self) -> Path: return self.folder.parent.parent / f'{self.folder.name}.safetensors'

class SweepScore(NamedTuple):
    dev: Score
    opt_step: int | None  # of the weights it was measured on

class Comparison(NamedTuple):
    '''How a row stands against the rest of a listing.'''
    eval_comparable: bool | None  # measured on the same data as the rest, None without a score
    best_comparable: bool | None
    dev_comparable: bool | None
    vs_base: float | None         # eval bpb minus the baseline's, where the two compare
    code_changed: list[str]       # the blocks and losses whose code is not the usual

# reading records, which anything can have edited, so every value is checked before it is used

DAMAGE = (errors.TMTError, OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError, RecursionError)

def number(value: Any) -> float:
    if value is None: return math.nan  # logs hold NaN as null

    validation.number(value)
    return float(value)

def whole(value: Any) -> int:
    validation.number(value, floats = False)
    validation.bounded(value, 'ge', 0)
    validation.bounded(value, 'lt', 2 ** 63)

    return value

def logged(folder: Path, name: str, opt_step: int) -> list[dict[str, Any]]:
    '''A log's rows up to opt_step. Later ones describe weights that were never saved.'''
    return [row for row in files.read_jsonl(folder / name) if whole(row.get('opt_step')) <= opt_step]

def recorded_sample(folder: Path, row: dict[str, Any]) -> Sample | None:
    validation.string(row.get('path'), 'samples.jsonl path')
    recorded = Path(row['path'])

    # found by name in this run's own folder, so a moved workspace works and no other file is ever read
    samples = folder.resolve() / 'samples'
    path = (samples / recorded.parent.name / recorded.name).resolve()

    return Sample(row['opt_step'], path) if path.is_relative_to(samples) and path.is_file() else None

# loading

def manifest_folders(root: Path) -> Iterator[Path]:
    '''Every manifest folder under root. Symlinked folders are followed, but only after the real ones, so that
    a link to a run does not rename it.'''
    walked = set()
    starts: list[types.FilePath] = [root]

    while starts:
        links = []

        for start in starts:
            for folder, subfolders, names in os.walk(start):
                real = os.path.realpath(folder)

                if real in walked: subfolders.clear()  # links can form a loop
                else:
                    walked.add(real)
                    subfolders.sort()
                    links += [link for name in subfolders if os.path.islink(link := os.path.join(folder, name))]
                    if 'manifest.json' in names and Path(folder).parent.name == 'manifest': yield Path(folder)

        starts = links

def find(paths: Iterable[types.FilePath]) -> list[Path]:
    '''The manifest folder of every run under each path, or of each checkpoint given.'''
    found = {}

    for path in map(Path, paths):
        validation.path_exists(path)

        folders = [records.manifest_dir(path)] if path.is_file() else sorted(manifest_folders(path))

        for folder in folders:
            if (folder / 'manifest.json').is_file(): found.setdefault(folder.resolve(), folder)

    return list(found.values())

def kept_best_note(path: Path) -> str | None:
    '''Where to look for a kept best, which is listed as no run of its own.'''
    if not path.is_file() or (records.manifest_dir(path) / 'manifest.json').is_file(): return None
    if (owner := records.kept_by(path)) is None: return None

    try: best = records.kept_record(owner)
    except DAMAGE: best = None

    if best is None: return f'{path} has no record of its own, and {owner} has none that describes it'
    return f'{path} is the best checkpoint kept by {owner}: eval bpb {best['bpb']:.4f} at opt step {best.get('opt_step')}'

def sweep_scores(sweep: Path, warn: Callable[[str], None]) -> dict[tuple[str, str], SweepScore]:
    '''Dev scores a sweep folder recorded, by run folder and checkpoint name, so a moved sweep still matches.'''
    if not (sweep / 'sweep.json').is_file(): return {}

    try:
        if (record := records.read_sweep(sweep)) is None: return {}  # no hashes, so the dev data is unknown

        dev = record['data']['dev']
        on = environment.data_identity(dev['files'], record['environment']['data'], dev['max_bytes'])
        results = records.read_results(sweep)

    except DAMAGE:
        warn(f'The record of the sweep in {texts.one_line(str(sweep))} is damaged, its dev scores are left out')
        return {}

    scores = {}
    damaged = results.damaged

    for row in results.rows:
        try:
            checkpoint = Path(row['run']['checkpoint'])
            score = Score(number(row['eval']['full']['bpb']), on)
            scores[checkpoint.parent.name, checkpoint.name] = SweepScore(score, row['run'].get('opt_step'))

        except DAMAGE: damaged += 1

    if damaged: warn(f'results.jsonl in {texts.one_line(str(sweep))} has {damaged} damaged row(s), left out of the dev scores')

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

def kept_score(run: Run, manifest: dict[str, Any]) -> Score | None:
    '''The run's best, or its kept best's if that is lower. The .best file holds it even where the run was
    stopped before it saved that step.'''
    try:
        if (kept := records.kept_record(run.checkpoint)) is None: return run.best

        if run.eval: on = run.eval.on
        else:
            data = manifest['data']['eval']
            on = environment.data_identity(data['files'], manifest['environment']['data'], data['max_bytes'])

        score = number(kept['bpb'])
        if kept.get('data') != on or (run.best and run.best.bpb <= score): return run.best

        return Score(score, on)

    except DAMAGE: return run.best  # the run reads without it

def load(folder: Path) -> Run:
    run = Run(folder, 'unreadable')

    try:
        manifest = records.read_manifest(run.checkpoint)

        run.step = whole(manifest['progress']['opt']['current'])
        if (params := manifest.get('param_count')) is not None: run.params = whole(params)

        if (seed := manifest['training'].get('init_seed')) is not None: validation.seed(seed)
        run.settings = {**configs.flatten_settings(manifest['model']), 'seed': seed}

        sources = manifest.get('environment', {}).get('sources', {})
        validation.instance(sources, dict, 'manifest.environment.sources')
        for value in sources.values(): validation.string(value, 'manifest.environment.sources')
        run.sources = sources

        run.origin = origin(manifest)

        rows = logged(folder, 'eval.jsonl', run.step)
        scores = [number(row.get('full', {}).get('bpb')) for row in rows]

        # a score logged without its data cannot be compared with any other
        if rows and 'data' in rows[-1]:
            on = rows[-1]['data']
            validation.string(on, 'eval.jsonl data')
            run.eval = Score(scores[-1], on)

            # a resume can change the eval data or byte budget
            alike = [score for row, score in zip(rows, scores) if row.get('data') == on]
            run.best = Score(min((score for score in alike if math.isfinite(score)), default = math.nan), on)

        run.best = kept_score(run, manifest)

        losses = logged(folder, 'loss.jsonl', run.step)
        if losses: run.speed = statistics.median(number(row['updates_per_sec']) for row in losses)

        run.history = {'loss': [number(row.get('loss_mean')) for row in losses], 'bpb': scores}

        if samples := logged(folder, 'samples.jsonl', run.step): run.sample = recorded_sample(folder, samples[-1])

        status = manifest['run']['status']
        validation.string(status, 'manifest.run.status')
        run.status = status

    # one damaged run should not hide the others
    except DAMAGE: run.status = 'unreadable'

    return run

def collect(paths: Iterable[types.FilePath], warn: Callable[[str], None] = lambda _: None) -> list[Run]:
    runs = [load(folder) for folder in find(paths)]
    shared = Counter(run.folder.parent.parent for run in runs)

    # each sweep is read once, however many of its candidates are listed
    sweeps = {sweep: sweep_scores(sweep, warn) for sweep in dict.fromkeys(run.checkpoint.parent.parent for run in runs)}

    for run in runs:
        folder = run.folder.parent.parent
        run.name = os.path.relpath(run.checkpoint if shared[folder] > 1 else folder).removesuffix('.safetensors')

        # a candidate trained since its sweep has other weights than the ones its dev score was measured on
        found = sweeps[run.checkpoint.parent.parent].get((run.checkpoint.parent.name, run.checkpoint.name))
        if found and found.opt_step == run.step: run.dev = found.dev

    return runs

# comparing

SORTS: dict[str, Callable[[Run], Any]] = {
    'run': lambda run: run.name,
    'step': lambda run: run.step,
    'params': lambda run: run.params,
    'bpb': lambda run: run.eval and run.eval.bpb,
    'best': lambda run: run.best and run.best.bpb,
    'dev': lambda run: run.dev and run.dev.bpb,
    'speed': lambda run: run.speed and -run.speed,  # fastest first
}

# the sorts by a score, and what says whether that score compares
SCORE_SORTS = {'bpb': 'eval_comparable', 'best': 'best_comparable', 'dev': 'dev_comparable'}

def ordered(runs: list[Run], key: str, base: Run | None = None) -> list[Run]:
    '''Lowest first. Scores measured on other data than the rest follow those that compare, and runs with no
    value, or NaN, come at the end.'''
    compared = compare(runs, base)

    def rank(run: Run) -> tuple:
        value = SORTS[key](run)
        missing = value is None or (isinstance(value, float) and math.isnan(value))
        apart = key in SCORE_SORTS and getattr(compared[run.folder], SCORE_SORTS[key]) is False

        return (missing, apart, 0 if missing else value, run.name)

    return sorted(runs, key = rank)

def reference(scores: Iterable[Score | None]) -> str | None:
    counts = Counter(score.on for score in scores if score is not None)
    return counts.most_common(1)[0][0] if counts else None

def differing(runs: list[Run]) -> list[str]:
    settings = [run.settings for run in runs if run.settings]
    names = dict.fromkeys(name for each in settings for name in each)

    return [name for name in names if len({repr(each.get(name)) for each in settings}) > 1]

def weighted(runs: list[Run]) -> list[Run]:
    '''Each row once for every run it stands for, so that a merged row counts as all of them. In the order of
    those runs' folders, so that a tie for the usual data or code goes the same way however the rows are sorted.'''
    each = [(folder, run) for run in runs for folder in run.members or (run.folder, )]
    return [run for _, run in sorted(each, key = lambda pair: pair[0])]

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

        values = {'bpb': over_seeds(lambda run: run.eval.bpb), 'best': over_seeds(lambda run: run.best.bpb)}
        if first.dev: values['dev'] = over_seeds(lambda run: run.dev.bpb)

        means = {name: statistics.fmean(each) for name, each in values.items()}
        speeds = [run.speed for run in group if run.speed]
        steps = [run.step for run in group]  # these differ under a time limit

        rows.append(dataclasses.replace(
            first,
            name = first.name if len(group) == 1 else f'{first.name} +{len(group) - 1}',
            step = first.step if len(set(steps)) == 1 else round(statistics.fmean(steps)),
            speed = statistics.median(speeds) if speeds else None,
            eval = Score(means['bpb'], first.eval.on), best = Score(means['best'], first.best.on),
            dev = first.dev and Score(means['dev'], first.dev.on),
            settings = {name: value for name, value in first.settings.items() if name != 'seed'},
            members = tuple(run.folder for run in group), seeds = len(seeds),
            spread = {name: statistics.stdev(each) for name, each in values.items() if len(each) > 1 and all(map(math.isfinite, each))}
        ))

    return rows + [run for run in runs if run.eval is None]  # nothing to average, but still a run

# settings

class ValueMean(NamedTuple):
    value: Any
    dev: float      # the mean over the runs with this value
    count: int

class SettingMeans(NamedTuple):
    name: str
    values: list[ValueMean]  # best first

def by_setting(runs: list[Run]) -> list[SettingMeans]:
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
            means = [ValueMean(value, statistics.fmean(each), len(each)) for value, each in scores.values()]
            summary.append(SettingMeans(name, sorted(means, key = lambda mean: mean.dev)))

    return summary

def changed_code(runs: list[Run], base: Run | None = None) -> dict[Path, list[str]]:
    '''The blocks and losses of each run whose code is not the code most runs, or the baseline, used.'''
    usual = {}
    for name in dict.fromkeys(name for run in runs for name in run.sources):
        usual[name] = Counter(run.sources[name] for run in weighted(runs) if name in run.sources).most_common(1)[0][0]

    if base is not None: usual.update(base.sources)

    return {run.folder: [name for name, value in run.sources.items() if value != usual.get(name, value)] for run in runs}

def compare(runs: list[Run], base: Run | None = None) -> dict[Path, Comparison]:
    '''Each row by its folder. The rest are held to the baseline's data and code, or else to what most runs used.'''
    def measured(run: Run) -> Score | None: return run.eval or run.best  # a kept best can be all there is

    each = weighted(runs)
    against = base and measured(base)
    held = against.on if against else reference(map(measured, each))
    dev = base.dev.on if base and base.dev else reference(run.dev for run in each)
    changed = changed_code(runs, base)

    def alike(score: Score | None, on: str | None) -> bool | None: return None if score is None else score.on == on

    def delta(run: Run) -> float | None:
        if not (run.eval and base and base.eval and run.eval.on == base.eval.on): return None

        difference = run.eval.bpb - base.eval.bpb
        return difference if math.isfinite(difference) else None

    return {
        run.folder: Comparison(alike(run.eval, held), alike(run.best, held), alike(run.dev, dev), delta(run), changed[run.folder])
        for run in runs
    }
