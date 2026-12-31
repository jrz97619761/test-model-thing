'''Grid sweeps: each combination of a grid's settings is trained and scored on the dev data.'''
from __future__ import annotations

from tmt.model import model, tokenizers

from tmt.runtime import benchmark, check, checkpoint, records, runtime

from tmt.util import validation, files, configs, progress, environment
from tmt.util.base import types, texts

import itertools
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

class SweepSettings(NamedTuple):
    '''What a sweep is asked to do.'''
    data: types.FilePath
    eval_data: types.FilePath
    dev_data: types.FilePath
    grid_path: types.FilePath
    config_path: types.FilePath
    output_path: types.FilePath

    name: str
    seed: int
    updates: int
    intervals: configs.Intervals
    sampling: configs.Sampling
    max_bytes: int = -1

    overrides: tuple[str, ...] = ()             # PATH=VALUE changes to the base config
    merges: tokenizers.Merges | None = None
    time_limit: float | None = None             # for each candidate

class SweepCandidate(NamedTuple):
    index: int
    seed: int
    config: configs.Config
    label: str = ''             # its swept settings

    params: int | None = None
    error: str | None = None    # why it failed its preflight
    warning: str | None = None  # what one that passed it warned about

    @property
    def described(self) -> str: return ', '.join(filter(None, (self.label, f'seed={self.seed}')))

class SweepRun(NamedTuple):
    model: model.Model
    checkpoint: Path
    score: dict[str, Any]
    opt_step: int | None = None  # of the weights that were scored

class SweepOutcome(NamedTuple):
    best: dict[str, Any] | None  # the result with the best dev score
    failures: int

class SweepPlan(NamedTuple):
    '''Everything a sweep works out, and checks, before it writes anything.'''
    settings: SweepSettings
    config: configs.Config
    grid: configs.Grid

    candidates: list[SweepCandidate]
    finished: list[dict[str, Any]]  # results a resumed sweep already has
    made_with: dict[str, Any]       # the code and data behind the sweep

    data: checkpoint.ByteFiles
    eval_data: checkpoint.ByteFiles
    dev_data: checkpoint.ByteFiles
    output: Path

    @property
    def done(self) -> set[int]: return {row['run']['index'] for row in self.finished}

    @property
    def failed(self) -> list[SweepCandidate]: return [candidate for candidate in self.candidates if candidate.error]

    @property
    def pending(self) -> list[SweepCandidate]:
        '''The candidates left to train.'''
        done = self.done
        return [candidate for candidate in self.candidates if candidate.index not in done and not candidate.error]

    @property
    def steps_to_train(self) -> int: return len(self.pending) * self.settings.updates

# candidates

def validate_grid(grid: Any, config: configs.Config) -> configs.GridAxes:
    axes = configs.grid_axes(grid, config)
    for value in axes.get(('seed', ), []): validation.seed(value, 'Sweep grid seed')

    # settings can depend on each other (opt.lower < opt.upper), so check every candidate before the first run
    paths = [path for path in axes if path != ('seed', )]
    for values in itertools.product(*(axes[path] for path in paths)):
        checkpoint.validate_config(configs.override(config, dict(zip(paths, values))))

    return axes

def sweep_candidate(
    index: int, seed: int, paths: list[configs.SettingPath], values: tuple[Any, ...], config: configs.Config
) -> SweepCandidate:
    overrides = dict(zip(paths, values))
    run_seed = overrides.pop(('seed', ), seed)

    return SweepCandidate(index, run_seed, configs.override(config, overrides))

def candidate_path(output: Path, name: str, index: int) -> Path:
    run = f'{name}_{index:04d}'
    return output / run / f'{run}.safetensors'

# records

def sweep_record(plan: SweepPlan) -> dict[str, Any]:
    '''The part of sweep.json that says what the sweep is, which a resume has to match.'''
    settings = plan.settings

    return {
        'environment': plan.made_with,
        'name': settings.name,
        'tokenizer': tokenizers.merges_hash(settings.merges),
        'model': checkpoint.validate_config(plan.config).dump(),
        'grid': plan.grid,
        'data': {
            'train': checkpoint.data_record(plan.data),
            'eval': checkpoint.data_record(plan.eval_data, settings.max_bytes),
            'dev': checkpoint.data_record(plan.dev_data, settings.max_bytes)
        },
        'training': {
            'seed': settings.seed,
            'updates': settings.updates,
            **runtime.training_options(False, settings.time_limit)
        },
        'intervals': settings.intervals._asdict(),
        'sampling': settings.sampling._asdict()
    }

def read_recorded(output: Path) -> dict[str, Any]:
    '''The record of a sweep that can be resumed.'''
    recorded = records.read_sweep(output)
    validation.require(recorded is not None, f'The sweep in {texts.escape(output)} was made by an older tmt and cannot be resumed')

    return recorded

def recorded_sweep_settings(output: types.FilePath) -> dict[str, Any]:
    output = Path(output)
    if not (output / 'sweep.json').is_file(): return {}  # the resume itself reports the missing file

    recorded = read_recorded(output)
    with validation.from_file(output / 'sweep.json'): return records.recorded_reporting(recorded, 'sweep.json')

def sweep_differences(recorded: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    differing = []

    if recorded['name'] != expected['name']: differing.append(f'--name (was {recorded['name']})')
    if recorded.get('tokenizer') != expected['tokenizer']: differing.append('--bpe')
    if recorded.get('grid') != expected['grid']: differing.append('GRID')

    was, now = (configs.flatten_settings(record['model']) for record in (recorded, expected))
    differing += [f'{key} (was {json.dumps(was.get(key))})' for key in was | now if was.get(key) != now.get(key)]

    for key, flag in (('seed', 'SEED'), ('updates', '--steps'), ('time_limit', '--time-limit')):
        if key == 'seed' and 'seed' in expected['grid']: continue  # no candidate uses SEED
        if (value := recorded['training'].get(key)) != expected['training'].get(key):
            differing.append(f'{flag} (was {'unset' if value is None else value})')

    budget = recorded['data']['eval'].get('max_bytes')
    if budget != expected['data']['eval']['max_bytes']: differing.append(f'--length (was {budget})')

    # without the budget, which is compared above under its own flag
    for role, flag in (('train', '--data'), ('eval', '--eval-data'), ('dev', '--dev-data')):
        was, now = (records.recorded_identity(record, role, budget = False) for record in (recorded, expected))
        if was != now: differing.append(f'{flag} files')

    was, now = (record['environment']['sources'] for record in (recorded, expected))
    differing += [f'the code of {name}' for name, value in now.items() if was.get(name) != value]

    return differing

def finished_rows(output: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    '''The candidates a sweep folder already holds, once its settings are known to match this sweep's.'''
    validation.path_file(output / 'sweep.json')

    expected = json.loads(json.dumps(expected))  # compare as written
    differing = sweep_differences(read_recorded(output), expected)
    validation.require(
        not differing,
        lambda: f'--resume needs the settings of the sweep in {texts.escape(output)}, but these differ: {texts.escape(', '.join(differing))}'
    )

    results = records.read_results(output)
    validation.require(not results.damaged, f'results.jsonl in {texts.escape(output)} has rows that are not sweep results')

    return results.rows

class NumberedSweep(NamedTuple):
    candidates: list[SweepCandidate]
    finished: list[dict[str, Any]]  # the rows that belong to a candidate

def number_as_recorded(candidates: list[SweepCandidate], rows: list[dict[str, Any]]) -> NumberedSweep:
    '''A result belongs to the candidate with its config and seed, which keeps the number it was saved under.
    The rest take the free numbers, so a reordered grid never trains over a finished checkpoint.'''
    unmatched = list(rows)
    indexes: list[int | None] = []

    for candidate in candidates:
        made = (json.loads(json.dumps(checkpoint.validate_config(candidate.config).dump())), candidate.seed)
        row = next((row for row in unmatched if (row['model'], row['training'].get('seed')) == made), None)

        if row is not None: unmatched.remove(row)
        indexes.append(None if row is None else row['run']['index'])

    free = iter(sorted(set(range(1, len(candidates) + 1)) - set(indexes)))
    numbered = [
        candidate._replace(index = next(free) if index is None else index)
        for candidate, index in zip(candidates, indexes)
    ]

    return NumberedSweep(
        sorted(numbered, key = lambda candidate: candidate.index),
        [row for row in rows if not any(row is other for other in unmatched)]  # a duplicate equals its original
    )

# planning

def warn_unused(settings: SweepSettings, axes: configs.GridAxes, callback: progress.Callback) -> None:
    if ('seed', ) in axes:
        callback(progress.Progress(warning = f'SEED {settings.seed} is unused, the grid lists seeds {axes[('seed', )]}'))

    for setting in dict.fromkeys(entry.partition('=')[0] for entry in settings.overrides):
        if tuple(setting.split('.')) in axes:
            callback(progress.Progress(warning = f'--set {setting} has no effect, the grid lists that setting'))

def grid_candidates(settings: SweepSettings, config: configs.Config, axes: configs.GridAxes) -> list[SweepCandidate]:
    paths = list(axes)
    combinations = list(itertools.product(*(axes[path] for path in paths)))
    varied = [index for index, path in enumerate(paths) if len(axes[path]) > 1 and path != ('seed', )]

    return [
        sweep_candidate(index, settings.seed, paths, values, config)._replace(
            label = ', '.join(f'{'.'.join(paths[i])}={json.dumps(values[i])}' for i in varied)
        )
        for index, values in enumerate(combinations, 1)
    ]

def resume_plan(plan: SweepPlan) -> SweepPlan:
    '''The plan with the results its folder already holds, and its candidates numbered as they were.'''
    rows = finished_rows(plan.output, sweep_record(plan))
    candidates, finished = number_as_recorded(plan.candidates, rows)

    for row in finished:  # the folder may have moved since these were written
        row['run']['checkpoint'] = str(candidate_path(plan.output, plan.settings.name, row['run']['index']).resolve())

    return plan._replace(candidates = candidates, finished = finished)

def preflight_candidate(
    candidate: SweepCandidate, merges: tokenizers.Merges | None, held: list[list[bytes]], callback: progress.Callback
) -> SweepCandidate:
    found: list[str] = []

    try: candidate = candidate._replace(params = check.preflight(candidate.config, merges, candidate.seed, held, found.append))
    except Exception as error: candidate = candidate._replace(error = check.describe(error))

    # one line for each candidate: every gradient usually goes with the loss
    if found:
        candidate = candidate._replace(warning = found[0])
        callback(progress.Progress(warning = f'{candidate.described} preflight: {found[0]}'))

    return candidate

def preflight_plan(plan: SweepPlan, callback: progress.Callback) -> SweepPlan:
    settings, done = plan.settings, plan.done
    held = [list(data.get(settings.max_bytes)) for data in (plan.eval_data, plan.dev_data)]
    checked = []

    for count, candidate in enumerate(plan.candidates):
        callback(progress.Progress('preflight', progress.Count('candidate', count, len(plan.candidates))))

        if candidate.index not in done: candidate = preflight_candidate(candidate, settings.merges, held, callback)
        checked.append(candidate)

    return plan._replace(candidates = checked)

def plan_sweep(settings: SweepSettings, callback: progress.Callback = progress.ignore, resume: bool = False) -> SweepPlan:
    validation.string_filename(settings.name)
    runtime.TrainingRun.validate(
        settings.seed, settings.updates, settings.intervals, settings.sampling, settings.time_limit
    )
    config = checkpoint.load_config(settings.config_path, settings.overrides)

    validation.not_checkpoint(settings.grid_path, 'a grid JSON such as grid.json')
    grid = files.read_json(settings.grid_path)
    axes = validate_grid(grid, config)

    train_files = checkpoint.ByteFiles(settings.data)
    eval_files = checkpoint.ByteFiles(settings.eval_data).validate(settings.max_bytes, 'eval')
    dev_files = checkpoint.ByteFiles(settings.dev_data).validate(settings.max_bytes, 'dev')

    output = Path(settings.output_path)

    if not resume:
        validation.expectall([
            lambda: validation.path_notexists(output),
            lambda: validation.path_empty(output)
        ], or_gate = True, msg = f'Sweep output folder \'{texts.escape(output)}\' is non-empty, choose a different folder or --resume it')

    warn_unused(settings, axes, callback)
    candidates = grid_candidates(settings, config, axes)

    used = {key: cls for candidate in candidates for key, cls in model.classes(candidate.config).items()}
    made_with = environment.record(used, [path for each in (train_files, eval_files, dev_files) for path in each.filenames()])

    plan = SweepPlan(settings, config, grid, candidates, [], made_with, train_files, eval_files, dev_files, output)

    if resume: plan = resume_plan(plan)

    return preflight_plan(plan, callback)

# running

def sweep_run(candidate: SweepCandidate, plan: SweepPlan, callback: progress.Callback = progress.ignore) -> SweepRun:
    settings = plan.settings
    path = candidate_path(plan.output, settings.name, candidate.index)

    folder = records.manifest_dir(path)
    folder.mkdir(parents = True, exist_ok = True)
    files.write_json(folder / 'model.json', checkpoint.validate_config(candidate.config).dump())

    training = runtime.TrainingRun(
        path, plan.data.pattern, plan.eval_data.pattern,
        candidate.config, settings.merges, candidate.seed,
        settings.updates, settings.intervals, settings.sampling, False, settings.max_bytes, callback,
        time_limit = settings.time_limit
    )
    trained_model = training.run()

    trained = progress.Count('step', training.completed, settings.updates)
    score = benchmark.bpb_score(
        trained_model, list(plan.dev_data.get(settings.max_bytes)),
        callback = lambda event: callback(progress.Progress('scoring', trained, event.count))
    )
    return SweepRun(trained_model, path, score, training.opt_step)

def sweep_result(candidate: SweepCandidate, run: SweepRun, plan: SweepPlan) -> dict[str, Any]:
    return {
        'model': checkpoint.validate_config(candidate.config).dump(),
        'param_count': run.model.count(),
        'data': {
            'train': {'glob': plan.data.pattern},
            'dev': {'glob': plan.dev_data.pattern, 'max_bytes': plan.settings.max_bytes}
        },
        'training': {
            'seed': candidate.seed,
            'updates': plan.settings.updates
        },
        'eval': run.score,
        'run': {
            'index': candidate.index,
            'checkpoint': str(run.checkpoint.resolve()),
            'opt_step': run.opt_step
        }
    }

def sweep_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    '''The row with the lowest dev bpb. A NaN score cannot win.'''
    # rows read back from results.jsonl hold NaN as None
    scored = [row for row in rows if isinstance(score := row['eval']['full']['bpb'], float) and math.isfinite(score)]
    return min(scored, key = lambda row: row['eval']['full']['bpb'], default = None)

def record_failure(output: Path, candidate: SweepCandidate, kind: str, message: str) -> None:
    files.append_jsonl(output / 'failures.jsonl', {
        'index': candidate.index, 'settings': candidate.label, 'seed': candidate.seed,
        'error': records.error_record(kind, message)
    })

def sweep(
    settings: SweepSettings, callback: progress.Callback = progress.ignore,
    keep_going: bool = False, resume: bool = False
) -> SweepOutcome:
    '''Trains and scores every candidate.

    With keep_going, a failed candidate is listed in failures.jsonl and the sweep moves on. With resume,
    candidates that already have a result are skipped and the rest are trained from the start.'''

    plan = plan_sweep(settings, callback, resume)

    if not keep_going:
        listed = ''.join(f'\n\n    {candidate.index} ({candidate.described}): {candidate.error}' for candidate in plan.failed)
        validation.require(not plan.failed, lambda: texts.escape(
            f'Sweep preflight failed for {len(plan.failed)} of {len(plan.candidates)} candidates, nothing was trained:{listed}'
        ))

    output = plan.output
    output.mkdir(parents = True, exist_ok = True)
    (output / 'failures.jsonl').unlink(missing_ok = True)

    rows = list(plan.finished)
    if resume:  # drops any line a stopped sweep left half written
        if extra := len(files.read_jsonl(output / 'results.jsonl')) - len(rows):
            callback(progress.Progress(warning = f'Removing {extra} repeated row(s) from results.jsonl'))

        files.write_jsonl(output / 'results.jsonl', rows)

    completed, current, failures = len(rows), 0, 0

    start = files.stamp('iso')
    status = 'running'
    error_type = error_msg = ''

    def write_record() -> None:
        files.write_json(output / 'sweep.json', {
            **sweep_record(plan),
            'progress': {
                'completed': completed,
                'current': current
            },
            'run': {
                'start': start,
                'status': status,
                'error': records.error_record(error_type, error_msg)
            }
        })

    write_record()
    done = plan.done

    if plan.pending:
        limited = 'at most ' if settings.time_limit is not None else ''  # a time limit can end a candidate early
        steps = texts.counted(plan.steps_to_train, 'training step')
        callback(progress.Progress(note = f'Training {texts.counted(len(plan.pending), 'candidate')}, {limited}{steps}'))

    try:
        for candidate in plan.candidates:
            current = candidate.index
            if current in done: continue

            position = progress.Count('candidate', current, len(plan.candidates))

            if candidate.error:  # only reached with keep_going
                callback(progress.Progress(warning = f'{candidate.described} failed its preflight: {candidate.error}', run = position))
                record_failure(output, candidate, 'preflight', candidate.error)
                failures += 1
                continue

            try: run = sweep_run(candidate, plan, progress.tag(callback, run = position))
            except Exception as error:
                reason = f': {check.describe(error)}' if keep_going else ''
                callback(progress.Progress(warning = f'{candidate.described} failed{reason}', run = position))
                if not keep_going: raise

                record_failure(output, candidate, type(error).__name__, str(error))
                failures += 1
                continue

            row = sweep_result(candidate, run, plan)
            files.append_jsonl(output / 'results.jsonl', row)
            rows.append(row)

            if not math.isfinite(score := row['eval']['full']['bpb']):
                callback(progress.Progress(warning = f'dev bpb is {score}, so this candidate cannot win', run = position))

            completed += 1
            write_record()

        status = 'failed' if failures else 'complete'

    except KeyboardInterrupt:
        status = 'interrupted'
        raise

    except Exception as error:
        status = 'failed'

        error_type = type(error).__name__
        error_msg = str(error)

        raise

    finally: write_record()

    return SweepOutcome(sweep_best(rows), failures)
