from __future__ import annotations

from tmt.model import model, tokenizers

from tmt.runtime import benchmark, check, checkpoint

from tmt.util import validation, files, configs, progress, environment
from tmt.util.base import types, texts

import mlx.core as mx

from pathlib import Path
from typing import Any, Iterable, NamedTuple

import hashlib
import itertools
import json
import math
import time
import threading
import signal

# util


class Stamp(NamedTuple):
    iso: str
    file: str

def sample(model: model.Model, prompt: str, steps: int, seed: int):
    validation.seed(seed, 'sampling seed')
    snapshot = model.snapshot()

    try:
        model.reset()
        for token in model.tokenizer.encode(files.encode_text(prompt, 'Sample prompt')):
            _, (logits, _) = model.step(mx.array(token), frozen = True)

        key = mx.random.key(seed)
        generated = bytearray()

        while len(generated) < steps:
            key, sample_key = mx.random.split(key)

            token = int(model.sample(logits, key = sample_key).item())
            if token == 256: break

            generated.extend(model.tokenizer.decode(token)[:steps - len(generated)])
            _, (logits, _) = model.step(mx.array(token), frozen = True)

        model.evaluate()
        return bytes(generated)

    finally:
        model.restore(snapshot)
        model.evaluate()

def generate(
    model: model.Model, prompt: str, steps: int, seed: int, temp: float = -1.0,
    callback: progress.Callback = progress.ignore
):
    validation.seed(seed)
    validation.finite(temp, 'Temperature')

    validation.iterable_nonempty(prompt, 'Prompt')
    data = files.encode_text(prompt, 'Prompt')
    validation.positive(steps, 'Generation length', strict = False)

    model.reset()
    if temp >= 0.0: model.config = model.config.replace('hparams', temp = temp)

    generated = bytearray()
    with checkpoint.preserve_seed():
        mx.random.seed(seed)

        callback(progress.Progress('reading prompt'))
        for token in model.tokenizer.encode(data):
            _, (logits, _) = model.step(mx.array(token), frozen = True)

        while len(generated) < steps:
            token = int(model.sample(logits).item())
            if token == 256: break

            generated.extend(model.tokenizer.decode(token)[:steps - len(generated)])
            callback(progress.Progress(count = progress.Count('byte', len(generated), steps)))
            _, (logits, _) = model.step(mx.array(token), frozen = True)

    return bytes(generated)

# manifests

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

def recorded_settings(path: types.FilePath) -> dict[str, Any]:
    '''The data and reporting settings of the checkpoint's last run, named as train resume names them.'''
    manifest = read_manifest(path)
    if manifest is None: return {}

    settings = {}
    if manifest['training'].get('keep_best'): settings['keep_best'] = True

    if (data := manifest.get('data')) is not None:
        validation.instance(data, dict, 'manifest.data')
        for name, role in (('data', 'train'), ('eval_data', 'eval')):
            validation.instance(data.get(role), dict, f'manifest.data.{role}')
            validation.instance(data[role].get('glob'), str, f'manifest.data.{role}.glob')
            settings[name] = data[role]['glob']

        budget = data['eval'].get('max_bytes')
        validation.number(budget, 'manifest.data.eval.max_bytes', floats = False)
        if budget > 0: settings['length'] = budget  # a library run can read whole files, which no --length says

    for name, key, record in (('intervals', 'intervals', configs.Intervals), ('sample', 'sampling', configs.Sampling)):
        if (values := manifest.get(key)) is None: continue

        validation.instance(values, dict, f'manifest.{key}')
        validation.key_difference(values, record._fields, f'manifest.{key}')
        settings[name] = record(**values)

    return settings

# training run

def training_options(keep_best: bool, time_limit: float | None) -> dict[str, Any]:
    '''The optional settings a manifest records, only when they are on.'''
    options = {'keep_best': keep_best, 'time_limit': time_limit}
    return {name: value for name, value in options.items() if value}

def run_manifest(
    config: configs.Config,
    train_files: checkpoint.ByteFiles, eval_files: checkpoint.ByteFiles,

    seed: int, updates: int, resume: bool,
    intervals: configs.Intervals, sampling: configs.Sampling, max_bytes: int,
    
    completed: int, initial_opt_step: int, opt_step: int,
    start: str, checkpoint_path: str, status: str, error_type: str, error_msg: str, param_count: int,
    made_with: dict[str, Any], options: dict[str, Any] = {}
) -> dict[str, Any]:
    return {
        'model': checkpoint.validate_config(config).dump(),
        'param_count': param_count,
        'environment': made_with,
        'data': {
            'train': {
                'glob': train_files.pattern,
                'files': train_files.filenames()
            },
            'eval': {
                'glob': eval_files.pattern,
                'files': eval_files.filenames(),
                'max_bytes': max_bytes
            }
        },
        'training': {
            'seed': seed,
            'updates': updates,
            'resume': resume,
            **options
        },
        'intervals': intervals._asdict(),
        'sampling': sampling._asdict(),
        'progress': {
            'completed': completed,
            'opt': {
                'initial': initial_opt_step,
                'current': opt_step
            }
        },
        'run': {
            'start': start,
            'checkpoint': checkpoint_path,
            'status': status,
            'error': {
                'type': error_type,
                'msg': error_msg
            } if error_type else None
        }
    }

class TrainingRun:
    def __init__(
            self,
            path: types.FilePath, data: types.FilePath, eval_data: types.FilePath,
            config: configs.Config | None, merges: tokenizers.Merges | None, seed: int, updates: int,
            intervals: configs.Intervals, sampling: configs.Sampling,
            resume: bool = False, max_bytes: int = -1, callback: progress.Callback = progress.ignore,
            keep_best: bool = False, time_limit: float | None = None
        ):
        TrainingRun.validate(seed, updates, intervals, sampling)
        if time_limit is not None: validation.positive(time_limit, 'Time limit')
        callback(progress.Progress('loading'))

        # options

        self.path = path
        self.seed = seed
        self.updates = updates

        self.intervals = intervals
        self.sampling = sampling

        self.resume = resume
        self.max_bytes = max_bytes
        self.callback = callback

        # file handling

        self.files = checkpoint.ByteFiles(data).shuffle(self.seed)
        self.eval_files = checkpoint.ByteFiles(eval_data).validate(self.max_bytes, 'eval')

        if resume: self.model, self.config = checkpoint.load(self.path)
        else:
            validation.none(config, 'New model config', invert = True)
            checkpoint.validate_config(config)

            with checkpoint.preserve_seed():
                checkpoint.seed(self.seed)
                self.model = model.Model(config, merges)
                self.config = self.model.config  # with core.vocab filled in from the tokenizer

        # BPE can merge a short eval budget into single tokens, which leaves eval nothing to score;
        # check before training so the first eval cannot fail after steps that were never saved
        documents = list(self.eval_files.get(self.max_bytes))
        validation.require(
            benchmark.bpb_targets(self.model, documents, [self.model.tokenizer.encode(document) for document in documents]),
            f'Eval glob {texts.escape(repr(self.eval_files.pattern))} has no next-token target within the byte budget {self.max_bytes} after tokenization'
        )

        self.environment = environment.record(model.classes(self.config), [*self.files.filenames(), *self.eval_files.filenames()])

        # directories

        self.checkpoint = Path(path)
        self.checkpoint.parent.mkdir(parents = True, exist_ok = True)

        self.manifest_dir = manifest_dir(self.checkpoint)
        self.manifest_dir.mkdir(parents = True, exist_ok = True)

        self.sample_dir = self.manifest_dir / 'samples' / files.stamp('file')

        # progress

        self.completed = self.logged = self.evaluated = 0
        self.initial_opt_step = self.opt_step

        self.loss = self.loss_sum = 0.0
        self.nll_sum = 0.0
        self.nll_bytes = 0
        self.loss_components = {}

        self.time_limit = time_limit
        self.trained = 0.0  # seconds spent on training steps alone, measured only under a time limit
        self.keep_best = keep_best
        self.best_path = self.checkpoint.with_name(f'{self.checkpoint.stem}.best.safetensors')
        self.best = self.recorded_best() if keep_best and resume else None

        self.stamp = Stamp(files.stamp('iso'), files.stamp('file'))
        self.start = self.last_report = time.perf_counter()

        self.status = 'running'
        self.error_type = self.error_msg = ''

        self.interrupted = False
        self.warned = False

    @property
    def opt_step(self) -> int: return int(self.model.optimizer.opt.state['step'].item())

    @staticmethod
    def validate(seed: int, updates: int, intervals: configs.Intervals, sampling: configs.Sampling):
        validation.seed(seed)
        validation.seed(sampling.seed)
        validation.iterable_nonempty(sampling.prompt, 'Sample prompt')
        files.encode_text(sampling.prompt, 'Sample prompt')

        for name, value in zip(
            ('updates', 'sample_length', 'log_interval', 'save_interval', 'eval_interval', 'sample_interval'),
            (updates, sampling.length, *intervals)
        ): validation.positive(value, name)

    # logging and saving

    def notify(self, phase: str | None = None, part: progress.Count | None = None) -> None:
        if self.interrupted: phase = f'interrupted, {phase or 'stopping'}'

        # every update is one optimizer step, so the count needs no read from the optimizer state
        self.callback(progress.Progress(
            phase, progress.Count('step', self.completed, self.updates), part,
            opt_step = self.initial_opt_step + self.completed,
            loss = self.loss if self.completed else None,
            time_left = None if self.time_limit is None else max(self.time_limit - self.trained, 0.0)
        ))

    def check_finite(self, value: float, name: str) -> None:
        if math.isfinite(value) or self.warned: return

        self.warned = True
        self.callback(progress.Progress(
            warning = f'{name} became {value} at opt step {self.initial_opt_step + self.completed}, the run continues'
        ))

    def report(self, file: str, data: dict[str, Any]) -> dict[str, Any]:
        files.append_jsonl(self.manifest_dir / file, {
            'completed': self.completed,
            'opt_step': self.opt_step,

            **data
        })

        return data

    def report_loss(self) -> None:
        now = time.perf_counter()
        interval = self.completed - self.logged

        self.report('loss.jsonl', {
            'loss': self.loss,
            'loss_mean': self.loss_sum / interval,
            'loss_components': {
                name: value / interval
                for name, value in self.loss_components.items()
            },
            'train_bpb': self.nll_sum / (math.log(2.0) * self.nll_bytes) if self.nll_bytes else None,
            'train_scored_bytes': self.nll_bytes,

            'interval': interval,
            'elapsed': now - self.start,
            'updates_per_sec': interval / max(now - self.last_report, 1e-9)
        })

        self.logged = self.completed
        self.last_report = now

        self.loss_sum = 0.0
        self.loss_components.clear()
        self.nll_sum = 0.0
        self.nll_bytes = 0

    def report_sample(self) -> None:
        self.notify('sampling')
        sampled = sample(self.model, self.sampling.prompt, self.sampling.length, self.sampling.seed)
        step = self.opt_step

        self.sample_dir.mkdir(parents = True, exist_ok = True)

        destination = self.sample_dir / f'step_{step:012d}.bin'
        files.write_bytes(destination, sampled)

        self.report('samples.jsonl', {
            'prompt': self.sampling.prompt,
            'seed': self.sampling.seed,
            'length': len(sampled),

            'path': str(destination.resolve())
        })

    def report_eval(self) -> None:
        self.notify('evaluating')
        bpb = benchmark.bpb_score(
            self.model, list(self.eval_files.get(self.max_bytes)),
            callback = lambda event: self.notify('evaluating', event.count)
        )
        self.report('eval.jsonl', bpb)
        self.check_finite(score := bpb['full']['bpb'], 'Eval bpb')

        if self.keep_best and math.isfinite(score) and (self.best is None or score < self.best['bpb']): self.save_best(score)

        self.evaluated = self.completed

    def recorded_best(self) -> dict[str, Any] | None:
        '''The best score an earlier run kept, if its checkpoint exists and it was scored on the same data.'''
        record = self.manifest_dir / 'best.json'
        if not (record.is_file() and self.best_path.is_file()): return None

        best = files.read_json(record)
        validation.instance(best, dict, 'best.json')
        validation.number(best.get('bpb'), 'best.json bpb')

        same = (best.get('files'), best.get('max_bytes')) == (self.eval_files.filenames(), self.max_bytes)
        return best if same else None

    def save_best(self, score: float) -> None:
        self.notify('saving best')
        checkpoint.save(self.best_path, self.model, self.config, self.model.tokenizer.mergelist())

        self.best = files.write_json(self.manifest_dir / 'best.json', {
            'bpb': score, 'opt_step': self.opt_step,
            'files': self.eval_files.filenames(), 'max_bytes': self.max_bytes
        })

    def save(self) -> None:
        self.notify('saving')
        checkpoint.save(self.checkpoint, self.model, self.config, self.model.tokenizer.mergelist())

        self.write_manifest()

    def write_manifest(self, saved: bool = True) -> None:
        files.write_json(self.manifest_dir / 'manifest.json', run_manifest(
            self.config, self.files, self.eval_files,
            self.seed, self.updates, self.resume,

            self.intervals, self.sampling,

            self.max_bytes, self.completed, self.initial_opt_step, self.opt_step,
            self.stamp.iso, str(self.checkpoint.resolve()) if saved else None,
            self.status, self.error_type, self.error_msg, self.model.count(), self.environment,
            training_options(self.keep_best, self.time_limit)
        ))

    # training

    @property
    def finished(self) -> bool:
        return self.completed >= self.updates or (self.time_limit is not None and self.trained >= self.time_limit)

    def check_interrupt(self) -> None:
        if self.interrupted:
            self.save()
            raise KeyboardInterrupt

    def check_intervals(self) -> None:
        if self.completed % self.intervals.log == 0: self.report_loss()
        if self.completed % self.intervals.eval == 0: self.report_eval()
        if self.completed % self.intervals.sample == 0: self.report_sample()
        if self.completed % self.intervals.save == 0: self.save()

    def single_pass(self) -> None:
        start = self.completed

        for data in self.files.get():
            self.check_interrupt()
            data = self.model.tokenizer.encode(data)

            self.model.reset()

            for index in range(len(data)):
                self.check_interrupt()

                end = (index == len(data) - 1)
                components: dict[str, float] = {}

                target = 256 if end else data[index + 1]
                if self.time_limit is not None: began = time.perf_counter()
                loss, (_, _) = self.model.train_step(model.ModelInputs(data[index], target, end), components)

                self.completed += 1

                self.loss = float(loss.item())
                if self.time_limit is not None: self.trained += time.perf_counter() - began
                self.loss_sum += self.loss
                self.check_finite(self.loss, 'Training loss')

                for name, value in components.items():
                    total = self.loss_components.get(name, 0.0)
                    self.loss_components[name] = total + value

                name = self.model.loss.nll
                if name is not None and target != 256 and name in components:
                    self.nll_sum += components[name]
                    self.nll_bytes += len(self.model.tokenizer.decode(target))

                self.check_intervals()
                self.notify()

                if self.finished: break
                
            if self.finished: break

        self.check_interrupt()
        validation.bounded(self.completed, 'ne', start, err = 'Failed to locate valid training targets')

    def run(self) -> model.Model:
        def interrupt(*_): self.interrupted = True

        # interrupt handler

        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                handler = signal.getsignal(signum)
                if handler is not None:
                    handlers[signum] = handler
                    signal.signal(signum, interrupt)

        # training run

        try:
            if self.resume and (self.manifest_dir / 'manifest.json').exists():
                (self.manifest_dir / 'manifest.json').rename(self.manifest_dir / f'manifest_old_{self.stamp.file}.json')

            for name in ('loss.jsonl', 'samples.jsonl', 'eval.jsonl'):
                log = self.manifest_dir / name
                if self.resume:
                    with log.open('a'): pass
                else:
                    files.write_text(log, '')

            self.write_manifest(saved = self.resume)

            self.notify()
            while not self.finished: self.single_pass()

            if self.completed != self.evaluated: self.report_eval()
            self.check_interrupt()
            self.save()

            if self.interrupted: raise KeyboardInterrupt
            self.status = 'complete'

        except KeyboardInterrupt:
            self.status = 'interrupted'
            raise

        except Exception as error:
            self.status = 'failed'

            self.error_type = type(error).__name__
            self.error_msg = str(error)

            raise

        finally:
            try:
                self.write_manifest()

                if self.completed != self.logged: self.report_loss()

            finally:
                for signum, handler in handlers.items(): signal.signal(signum, handler)

        return self.model

def inspect(path: types.FilePath) -> dict[str, Any]:
    model, config = checkpoint.load(path)

    summary = {
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'param_count': model.count(),
        'config': checkpoint.validate_config(config).dump(),
        'run': None
    }

    if (data := read_manifest(path)) is not None:
        summary['run'] = {
            'status': data['run'].get('status'),
            'seed': data['training'].get('seed'),
            'completed': data['progress'].get('completed')
        }

    return summary

# sweep run

def validate_grid(grid: Any, config: configs.Config) -> configs.GridAxes:
    axes = configs.grid_axes(grid, config)
    for value in axes.get(('seed', ), []): validation.seed(value, 'Sweep grid seed')

    # settings can depend on each other (opt.lower < opt.upper), so check every candidate before the first run
    paths = [path for path in axes if path != ('seed', )]
    for values in itertools.product(*(axes[path] for path in paths)):
        checkpoint.validate_config(configs.override(config, dict(zip(paths, values))))

    return axes

def sweep_manifest(
    config: configs.Config, grid: configs.Grid,
    train_files: checkpoint.ByteFiles, eval_files: checkpoint.ByteFiles, dev_files: checkpoint.ByteFiles,

    seed: int, updates: int, intervals: configs.Intervals, sampling: configs.Sampling, max_bytes: int,
    completed: int, current: int, start: str, status: str, error_type: str, error_msg: str,
    name: str, tokenizer: str | None, made_with: dict[str, Any], options: dict[str, Any] = {}
) -> dict[str, Any]:
    return {
        'environment': made_with,
        'name': name,
        'tokenizer': tokenizer,  # a hash of the merges, or None for bytes
        'model': checkpoint.validate_config(config).dump(),
        'grid': grid,
        'data': {
            'train': {
                'glob': train_files.pattern,
                'files': train_files.filenames()
            },
            'eval': {
                'glob': eval_files.pattern,
                'files': eval_files.filenames(),
                'max_bytes': max_bytes
            },
            'dev': {
                'glob': dev_files.pattern,
                'files': dev_files.filenames(),
                'max_bytes': max_bytes
            }
        },
        'training': {
            'seed': seed,
            'updates': updates,
            **options
        },
        'intervals': intervals._asdict(),
        'sampling': sampling._asdict(),
        'progress': {
            'completed': completed,
            'current': current
        },
        'run': {
            'start': start,
            'status': status,
            'error': {
                'type': error_type,
                'msg': error_msg
            } if error_type else None
        }
    }

class SweepCandidate(NamedTuple):
    index: int
    seed: int
    config: configs.Config

class SweepRun(NamedTuple):
    model: model.Model
    checkpoint: Path
    score: dict[str, Any]

def sweep_candidate(
    index: int, seed: int, paths: list[configs.SettingPath], values: tuple[Any, ...], config: configs.Config
) -> SweepCandidate:
    overrides = dict(zip(paths, values))
    run_seed = overrides.pop(('seed', ), seed)

    return SweepCandidate(index, run_seed, configs.override(config, overrides))

def sweep_run(
    candidate: SweepCandidate, output: Path, name: str,
    data: checkpoint.ByteFiles, eval_data: checkpoint.ByteFiles, dev_data: checkpoint.ByteFiles,

    updates: int, intervals: configs.Intervals, sampling: configs.Sampling, max_bytes: int,
    callback: progress.Callback = progress.ignore, merges: tokenizers.Merges | None = None,
    time_limit: float | None = None
) -> SweepRun:
    run_path = output / f'{name}_{candidate.index:04d}'
    run_path.mkdir(parents = True, exist_ok = True)

    manifest_dir = run_path / 'manifest' / f'{name}_{candidate.index:04d}'
    manifest_dir.mkdir(parents = True, exist_ok = True)
    files.write_json(
        manifest_dir / 'model.json',
        checkpoint.validate_config(candidate.config).dump()
    )

    checkpoint_dir = run_path / f'{name}_{candidate.index:04d}.safetensors'

    training = TrainingRun(
        checkpoint_dir, data.pattern, eval_data.pattern,
        candidate.config, merges, candidate.seed,
        updates, intervals, sampling, False, max_bytes, callback, time_limit = time_limit
    )
    model = training.run()

    trained = progress.Count('step', training.completed, updates)
    score = benchmark.bpb_score(
        model, list(dev_data.get(max_bytes)),
        callback = lambda event: callback(progress.Progress('scoring', trained, event.count))
    )
    return SweepRun(model, checkpoint_dir, score)

def sweep_result(
    candidate: SweepCandidate, run: SweepRun,
    data: checkpoint.ByteFiles, dev_data: checkpoint.ByteFiles,
    updates: int, max_bytes: int
) -> dict[str, Any]:
    return {
        'model': checkpoint.validate_config(candidate.config).dump(),
        'param_count': run.model.count(),
        'data': {
            'train': {'glob': data.pattern},
            'dev': {'glob': dev_data.pattern, 'max_bytes': max_bytes}
        },
        'training': {
            'seed': candidate.seed,
            'updates': updates
        },
        'eval': run.score,
        'run': {
            'index': candidate.index,
            'checkpoint': str(run.checkpoint.resolve())
        }
    }

def sweep_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    '''The row with the lowest dev bpb. A NaN score cannot win.'''
    # rows read back from results.jsonl hold NaN as None
    scored = [row for row in rows if isinstance(score := row['eval']['full']['bpb'], float) and math.isfinite(score)]
    return min(scored, key = lambda row: row['eval']['full']['bpb'], default = None)

def tokenizer_hash(merges: tokenizers.Merges | None) -> str | None:
    return None if merges is None else hashlib.sha256(json.dumps(merges).encode()).hexdigest()

def finished_rows(output: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    '''The candidates a sweep folder already holds, once its settings are known to match this sweep's.'''
    validation.path_file(output / 'sweep.json')
    recorded = files.read_json(output / 'sweep.json')
    validation.instance(recorded, dict, 'sweep.json')

    expected = json.loads(json.dumps(expected))  # compare as written
    differing = [key for key in ('name', 'model', 'grid', 'data', 'training', 'tokenizer') if recorded.get(key) != expected[key]]
    validation.require(
        not differing,
        lambda: f'--resume needs the settings of the sweep in {texts.escape(output)}, but these differ: {', '.join(differing)}'
    )

    rows = files.read_jsonl(output / 'results.jsonl')
    validation.require(
        all(isinstance(row.get('run'), dict) and 'index' in row['run'] and 'eval' in row for row in rows),
        f'results.jsonl in {texts.escape(output)} has rows that are not sweep results'
    )

    return rows

class SweepPlan(NamedTuple):
    '''Everything a sweep works out, and checks, before it writes anything.'''
    config: configs.Config
    grid: configs.Grid

    candidates: list[SweepCandidate]
    labels: list[str]           # each candidate's swept settings
    params: list[int | None]
    errors: list[str | None]    # why a candidate failed its preflight
    finished: list[dict[str, Any]]  # results a resumed sweep already has

    data: checkpoint.ByteFiles
    eval_data: checkpoint.ByteFiles
    dev_data: checkpoint.ByteFiles
    output: Path

    @property
    def done(self) -> set[int]: return {row['run']['index'] for row in self.finished}

    @property
    def failed(self) -> list[tuple[int, str, str]]:
        return [(c.index, label, error) for c, label, error in zip(self.candidates, self.labels, self.errors) if error]

def plan_sweep(
    data: types.FilePath, eval_data: types.FilePath, dev_data: types.FilePath,
    grid_path: types.FilePath, config_path: types.FilePath, output_path: types.FilePath,

    name: str, seed: int, updates: int, intervals: configs.Intervals, sampling: configs.Sampling,
    max_bytes: int = -1, callback: progress.Callback = progress.ignore,
    overrides: Iterable[str] = (), merges: tokenizers.Merges | None = None, resume: bool = False,
    time_limit: float | None = None
) -> SweepPlan:
    validation.string_filename(name)
    TrainingRun.validate(seed, updates, intervals, sampling)
    if time_limit is not None: validation.positive(time_limit, 'Time limit')
    config = checkpoint.load_config(config_path, overrides)

    grid = files.read_json(grid_path)
    axes = validate_grid(grid, config)
    paths = list(axes)

    train_files = checkpoint.ByteFiles(data)
    eval_files = checkpoint.ByteFiles(eval_data).validate(max_bytes, 'eval')
    dev_files = checkpoint.ByteFiles(dev_data).validate(max_bytes, 'dev')

    output = Path(output_path)
    finished = []

    if resume:
        finished = finished_rows(output, sweep_manifest(
            config, grid,
            train_files, eval_files, dev_files,
            seed, updates, intervals, sampling, max_bytes,
            0, 0, '', '', '', '', name, tokenizer_hash(merges), {}, training_options(False, time_limit)
        ))
    else:
        validation.expectall([
            lambda: validation.path_notexists(output),
            lambda: validation.path_empty(output)
        ], or_gate = True, msg = f'Sweep output folder \'{texts.escape(output)}\' is non-empty, choose a different folder or --resume it')

    if ('seed', ) in axes:
        callback(progress.Progress(warning = f'SEED {seed} is unused, the grid lists seeds {axes[('seed', )]}'))

    combinations = list(itertools.product(*(axes[path] for path in paths)))
    candidates = [sweep_candidate(index, seed, paths, values, config) for index, values in enumerate(combinations, 1)]

    varied = [index for index, path in enumerate(paths) if len(axes[path]) > 1 and path != ('seed', )]
    labels = [', '.join(f'{'.'.join(paths[i])}={json.dumps(values[i])}' for i in varied) for values in combinations]

    held = [list(files_.get(max_bytes)) for files_ in (eval_files, dev_files)]
    params: list[int | None] = []
    errors: list[str | None] = []

    done_indexes = {row['run']['index'] for row in finished}

    for done, candidate in enumerate(candidates):
        callback(progress.Progress('preflight', progress.Count('candidate', done, len(candidates))))

        if candidate.index in done_indexes:
            params.append(None)
            errors.append(None)
            continue

        try:
            params.append(check.preflight(candidate.config, merges, candidate.seed, held))
            errors.append(None)

        except Exception as error:
            params.append(None)
            errors.append(check.describe(error))

    return SweepPlan(config, grid, candidates, labels, params, errors, finished, train_files, eval_files, dev_files, output)

def describe_candidate(label: str, seed: int) -> str: return ', '.join(filter(None, (label, f'seed={seed}')))

def sweep(
    data: types.FilePath, eval_data: types.FilePath, dev_data: types.FilePath,
    grid_path: types.FilePath, config_path: types.FilePath, output_path: types.FilePath,

    name: str, seed: int, updates: int, intervals: configs.Intervals, sampling: configs.Sampling,
    max_bytes: int = -1, callback: progress.Callback = progress.ignore,
    overrides: Iterable[str] = (), merges: tokenizers.Merges | None = None,
    keep_going: bool = False, resume: bool = False, time_limit: float | None = None
) -> dict[str, Any] | None:
    '''Trains every candidate and returns the row with the best dev score.

    With keep_going, a failed candidate is listed in failures.jsonl and the sweep moves on. With resume,
    candidates that already have a result are skipped and the rest are trained from the start.'''

    plan = plan_sweep(
        data, eval_data, dev_data, grid_path, config_path, output_path,
        name, seed, updates, intervals, sampling, max_bytes, callback, overrides, merges, resume, time_limit
    )

    if not keep_going:
        listed = ''.join(
            f'\n\n    {index} ({describe_candidate(label, plan.candidates[index - 1].seed)}): {error}'
            for index, label, error in plan.failed
        )
        validation.require(not plan.failed, lambda: texts.escape(
            f'Sweep preflight failed for {len(plan.failed)} of {len(plan.candidates)} candidates, nothing was trained:{listed}'
        ))

    config, grid, output = plan.config, plan.grid, plan.output
    train_files, eval_files, dev_files = plan.data, plan.eval_data, plan.dev_data
    candidates = len(plan.candidates)

    output.mkdir(parents = True, exist_ok = True)
    (output / 'failures.jsonl').unlink(missing_ok = True)

    rows = list(plan.finished)
    done = plan.done
    if resume:  # drops any line a stopped sweep left half written
        files.write_text(output / 'results.jsonl', ''.join(json.dumps(files.nullify(row)) + '\n' for row in rows))

    completed, current, failures = len(rows), 0, 0

    start = files.stamp('iso')
    status = 'running'
    error_type = error_msg = ''

    def write_record() -> None:
        files.write_json(output / 'sweep.json', sweep_manifest(
            config, grid,
            train_files, eval_files, dev_files,
            seed, updates, intervals, sampling, max_bytes,
            completed, current, start, status, error_type, error_msg,
            name, tokenizer_hash(merges), made_with, training_options(False, time_limit)
        ))

    used = {key: cls for candidate in plan.candidates for key, cls in model.classes(candidate.config).items()}
    paths = [path for each in (train_files, eval_files, dev_files) for path in each.filenames()]
    made_with = environment.record(used, paths)

    def record_failure(candidate: SweepCandidate, label: str, kind: str, message: str) -> None:
        nonlocal failures
        failures += 1

        files.append_jsonl(output / 'failures.jsonl', {
            'index': candidate.index, 'settings': label, 'seed': candidate.seed,
            'error': {'type': kind, 'msg': message}
        })

    write_record()

    try:
        for candidate, label, broken in zip(plan.candidates, plan.labels, plan.errors):
            current = index = candidate.index
            if index in done: continue

            position = progress.Count('run', index, candidates)
            described = describe_candidate(label, candidate.seed)

            if broken:  # only reached with keep_going
                callback(progress.Progress(warning = f'{described} failed its preflight: {broken}', run = position))
                record_failure(candidate, label, 'preflight', broken)
                continue

            try:
                run = sweep_run(
                    candidate, output, name,
                    train_files, eval_files, dev_files,
                    updates, intervals, sampling, max_bytes,
                    progress.tag(callback, run = position), merges, time_limit
                )

            except Exception as error:
                reason = f': {check.describe(error)}' if keep_going else ''
                callback(progress.Progress(warning = f'{described} failed{reason}', run = position))
                if not keep_going: raise

                record_failure(candidate, label, type(error).__name__, str(error))
                continue

            row = sweep_result(candidate, run, train_files, dev_files, updates, max_bytes)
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

    return sweep_best(rows)
