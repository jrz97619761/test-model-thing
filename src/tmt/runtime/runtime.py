from __future__ import annotations

from tmt.model import model, tokenizers

from tmt.runtime import benchmark, check, checkpoint, records

from tmt.util import validation, files, configs, progress, environment, interrupts
from tmt.util.base import types, texts, errors

import mlx.core as mx

from pathlib import Path
from typing import Any, NamedTuple

import math
import time
import sys
import typing

# util


class Stamp(NamedTuple):
    iso: str
    file: str

def sample(model: model.Model, prompt: str, steps: int, seed: int, callback: progress.Callback = progress.ignore):
    validation.seed(seed, 'sampling seed')
    snapshot = model.snapshot()

    try:
        model.reset()
        generated = bytearray()

        def report() -> None: callback(progress.Progress(count = progress.Count('byte', len(generated), steps)))

        for token in model.tokenizer.encode(files.encode_text(prompt, 'Sample prompt')):
            report()
            _, (logits, _) = model.step(mx.array(token), frozen = True)

        key = mx.random.key(seed)

        while len(generated) < steps:
            report()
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

def recorded_reporting(record: dict[str, Any], name: str) -> dict[str, Any]:
    settings = {}

    for option, key, cls in (('intervals', 'intervals', configs.Intervals), ('sample', 'sampling', configs.Sampling)):
        if (values := record.get(key)) is None: continue

        validation.instance(values, dict, f'{name}.{key}')
        validation.key_difference(values, cls._fields, f'{name}.{key}')
        for field, tp in typing.get_type_hints(cls).items(): validation.instance(values[field], tp, f'{name}.{key}.{field}')
        settings[option] = cls(**values)

    return settings

def recorded_settings(path: types.FilePath) -> dict[str, Any]:
    '''The data and reporting settings of the checkpoint's last run, named as train resume names them.'''
    if (source := records.settings_source(path)) is None: return {}

    with validation.from_file(records.manifest_dir(source) / 'manifest.json'):
        return manifest_settings(records.read_manifest(source), keep_best = source == Path(path))

def manifest_settings(manifest: dict[str, Any], keep_best: bool) -> dict[str, Any]:
    settings = {}
    if keep_best and manifest['training'].get('keep_best'): settings['keep_best'] = True

    if (data := manifest.get('data')) is not None:
        validation.instance(data, dict, 'manifest.data')
        for name, role in (('data', 'train'), ('eval_data', 'eval')):
            validation.instance(data.get(role), dict, f'manifest.data.{role}')
            validation.instance(data[role].get('glob'), str, f'manifest.data.{role}.glob')
            settings[name] = data[role]['glob']

        budget = data['eval'].get('max_bytes')
        validation.number(budget, 'manifest.data.eval.max_bytes', floats = False)
        if budget > 0: settings['length'] = budget  # a library run can read whole files, which no --length says

    return {**settings, **recorded_reporting(manifest, 'manifest')}

# lineage: the stretches of training behind a checkpoint, oldest first, each with its data identity, its code
# sources and the opt step it reached. One that ran to the end of a time limit also holds what was asked of it.

type Lineage = list[dict[str, Any]]

def lineage_to(lineage: Lineage, opt_step: int) -> Lineage | None:
    '''The training that led to a checkpoint at opt_step, or None when the record stops short of it.'''
    kept, reached = [], 0

    for segment in lineage:
        if reached >= opt_step: break

        # taken part way, as a kept best can be, so what was asked of the segment does not describe it
        if segment['end'] > opt_step: segment = {'data': segment['data'], 'sources': segment['sources'], 'end': opt_step}

        kept.append(segment)
        reached = segment['end']

    return kept if reached == opt_step else None

def extend_lineage(
    lineage: Lineage, data: str, sources: dict[str, str], end: int, asked: dict[str, Any] | None = None
) -> Lineage:
    '''Adds the training that reached `end`. It stays a segment of its own, even on the same data and code as
    the one before it, since a resume starts the data again.'''
    if end == (lineage[-1]['end'] if lineage else 0): return lineage

    segment = {'data': data, 'sources': sources, 'end': end}
    if asked: segment['asked'] = asked

    return [*lineage, segment]

class Inherited(NamedTuple):
    '''What a resume carries forward from the last manifest, None where that does not say.'''
    init_seed: int | None = None
    lineage: Lineage | None = None

def inherited(path: types.FilePath, opt_step: int) -> Inherited:
    if (source := records.settings_source(path)) is None: return Inherited()

    # a damaged manifest must not stop a resume that takes nothing else from it
    try:
        training = records.read_manifest(source)['training']
        seed, lineage = training.get('init_seed'), training.get('lineage')

        validation.seed(seed)
        if lineage is not None: lineage = lineage_to(lineage, opt_step)

    except (errors.TMTError, KeyError, TypeError): return Inherited()

    return Inherited(seed, lineage)

# training run

class Abandoned(Exception):
    '''Raised inside an eval or sample by an interrupt, which drops it so that the run can save and stop.'''

def drop_unsaved(log: Path, opt_step: int, stamp: str) -> int:
    '''Removes the rows past opt_step, which the checkpoint does not hold, and says how many. The log is
    copied aside first, since the checkpoint may be an older copy put back by hand.'''
    rows = files.read_jsonl(log)
    kept = [row for row in rows if not (isinstance(step := row.get('opt_step'), int) and step > opt_step)]

    if dropped := len(rows) - len(kept):
        files.write_bytes(log.with_name(f'{log.stem}_old_{stamp}.jsonl'), log.read_bytes())
        files.write_jsonl(log, kept)

    return dropped

def training_options(keep_best: bool, time_limit: float | None) -> dict[str, Any]:
    '''The optional settings a manifest records, only when they are on.'''
    options = {'keep_best': keep_best, 'time_limit': time_limit}
    return {name: value for name, value in options.items() if value}

def run_manifest(
    config: configs.Config,
    train_files: checkpoint.ByteFiles, eval_files: checkpoint.ByteFiles,

    seed: int, init_seed: int | None, lineage: Lineage | None, updates: int, resume: bool,
    intervals: configs.Intervals, sampling: configs.Sampling, max_bytes: int,
    
    completed: int, initial_opt_step: int, opt_step: int,
    start: str, checkpoint_path: str, status: str, error_type: str, error_msg: str, param_count: int,
    tokenizer: str | None, made_with: dict[str, Any], options: dict[str, Any] = {}
) -> dict[str, Any]:
    return {
        'model': checkpoint.validate_config(config).dump(),
        'param_count': param_count,
        'tokenizer': tokenizer,  # a hash of the merges, or None for bytes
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
            'init_seed': init_seed,  # the seed the model was built with, which a resume carries forward
            'lineage': lineage,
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
        TrainingRun.validate(seed, updates, intervals, sampling, time_limit)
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

            self.model = check.build(config, merges, self.seed)
            self.config = self.model.config  # with core.vocab filled in from the tokenizer

        # BPE can merge a short eval budget into single tokens, which leaves eval nothing to score;
        # check before training so the first eval cannot fail after steps that were never saved
        benchmark.require_targets(
            self.model, list(self.eval_files.get(self.max_bytes)),
            f'Eval glob {texts.escape(repr(self.eval_files.pattern))} has no next-token target within the byte budget {self.max_bytes} after tokenization'
        )

        self.tokenizer = tokenizers.merges_hash(self.model.tokenizer.mergelist())
        self.environment = environment.record(model.classes(self.config), [*self.files.filenames(), *self.eval_files.filenames()])
        self.eval_identity = environment.data_identity(self.eval_files.filenames(), self.environment['data'], self.max_bytes)
        # sorted, since the seed shuffles the files
        self.train_identity = environment.data_identity(sorted(self.files.filenames()), self.environment['data'])

        # the kept best, checked before anything is written

        self.checkpoint = Path(path)
        self.manifest_dir = records.manifest_dir(self.checkpoint)
        self.inherited = inherited(self.checkpoint, self.opt_step) if resume else Inherited(seed, [])

        self.keep_best = keep_best
        self.best_path = records.best_path(self.checkpoint)
        self.best = self.recorded_best() if keep_best else None

        self.owner = records.kept_by(self.checkpoint) if resume else None
        if self.owner is not None and (records.manifest_dir(self.owner) / 'best.json').is_file():
            callback(progress.Progress(warning = f'Resuming overwrites {path}, the best checkpoint kept by {self.owner}'))

        # directories

        self.checkpoint.parent.mkdir(parents = True, exist_ok = True)
        self.manifest_dir.mkdir(parents = True, exist_ok = True)

        self.sample_dir = self.manifest_dir / 'samples' / files.stamp('file')

        # progress

        self.completed = self.logged = self.evaluated = 0
        self.initial_opt_step = self.opt_step

        self.loss = self.loss_sum = 0.0
        self.nll_sum = 0.0
        self.nll_bytes = 0
        self.loss_components = {}
        self.eval_bpb: float | None = None  # the latest score

        self.time_limit = time_limit
        self.trained = 0.0  # seconds spent on training steps alone, measured only under a time limit
        self.saved_step: int | None = None

        self.stamp = Stamp(files.stamp('iso'), files.stamp('file'))
        self.start = self.last_report = time.perf_counter()

        self.status = 'running'
        self.error_type = self.error_msg = ''

        self.interrupted = False
        self.warned = False

    @property
    def opt_step(self) -> int: return int(self.model.optimizer.opt.state['step'].item())

    @staticmethod
    def validate(
        seed: int, updates: int, intervals: configs.Intervals, sampling: configs.Sampling, time_limit: float | None = None
    ):
        if time_limit is not None:
            validation.finite(time_limit, 'Time limit')
            validation.positive(time_limit, 'Time limit')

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

    def abandon_if_interrupted(self, event: progress.Progress) -> None:
        if self.interrupted: raise Abandoned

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

        try: sampled = sample(
            self.model, self.sampling.prompt, self.sampling.length, self.sampling.seed, self.abandon_if_interrupted
        )
        except Abandoned: return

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

        def scored(event: progress.Progress) -> None:
            self.abandon_if_interrupted(event)
            self.notify('evaluating', event.count)

        try: bpb = benchmark.bpb_score(self.model, list(self.eval_files.get(self.max_bytes)), callback = scored)
        except Abandoned: return

        self.report('eval.jsonl', {**bpb, 'data': self.eval_identity})
        self.eval_bpb = score = bpb['full']['bpb']
        self.check_finite(score, 'Eval bpb')

        if self.keep_best and math.isfinite(score) and (self.best is None or score < self.best['bpb']): self.save_best(score)

        self.evaluated = self.completed

    def recorded_best(self) -> dict[str, Any] | None:
        '''The best an earlier run kept, unless it was scored on other data. Refuses to replace any other file.'''
        if not self.best_path.exists(): return None

        best = records.kept_record(self.checkpoint) if self.resume else None
        validation.require(
            best is not None,
            lambda: f'--keep-best would replace {texts.escape(self.best_path)}, which is not a best this run saved. '
            'Move that file or pass --no-keep-best'
        )

        if best.get('data') == self.eval_identity: return best

        self.callback(progress.Progress(
            warning = f'The eval data is not what the kept best (bpb {best['bpb']:.4f}) was scored on, starting a new best'
        ))
        return None

    def save_best(self, score: float) -> None:
        self.notify('saving best')
        checkpoint.save(self.best_path, self.model, self.config, self.model.tokenizer.mergelist())

        # a manifest under the best's own name describes weights that are gone now
        stale = records.manifest_dir(self.best_path) / 'manifest.json'
        if stale.is_file(): stale.rename(stale.with_name(f'manifest_old_{self.stamp.file}.json'))

        self.best = files.write_json(self.manifest_dir / 'best.json', {
            'bpb': score, 'opt_step': self.opt_step,
            'files': self.eval_files.filenames(), 'max_bytes': self.max_bytes, 'data': self.eval_identity,
            'sha256': environment.data_hashes([self.best_path])[str(self.best_path)]['sha256']
        })

    def save(self) -> None:
        self.notify('saving')
        checkpoint.save(self.checkpoint, self.model, self.config, self.model.tokenizer.mergelist())
        self.saved_step = self.opt_step

        # the owner's record would now claim a score this file no longer holds
        if self.owner is not None: (records.manifest_dir(self.owner) / 'best.json').unlink(missing_ok = True)

        self.write_manifest()

    def lineage(self, opt_step: int) -> Lineage | None:
        if self.inherited.lineage is None: return None

        # a run stopped any other way is described by where it got to, not by what was asked of it
        asked = None
        if self.time_limit and self.status == 'complete': asked = {'updates': self.updates, 'time_limit': self.time_limit}

        return extend_lineage(self.inherited.lineage, self.train_identity, self.environment['sources'], opt_step, asked)

    def write_manifest(self) -> None:
        # it describes the checkpoint on disk, so it names no step or file that was never saved
        step = self.initial_opt_step if self.saved_step is None else self.saved_step
        saved = self.resume or self.saved_step is not None

        files.write_json(self.manifest_dir / 'manifest.json', run_manifest(
            self.config, self.files, self.eval_files,
            self.seed, self.inherited.init_seed, self.lineage(step), self.updates, self.resume,

            self.intervals, self.sampling,

            self.max_bytes, step - self.initial_opt_step, self.initial_opt_step, step,
            self.stamp.iso, str(self.checkpoint.resolve()) if saved else None,
            self.status, self.error_type, self.error_msg, self.model.count(), self.tokenizer, self.environment,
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

        handlers = interrupts.install(interrupt)

        # training run

        try:
            # archived as a copy, so that a kill before the rewrite does not hide the run
            if self.resume and (current := self.manifest_dir / 'manifest.json').exists():
                files.write_bytes(self.manifest_dir / f'manifest_old_{self.stamp.file}.json', current.read_bytes())

            dropped = 0

            for name in ('loss.jsonl', 'samples.jsonl', 'eval.jsonl'):
                log = self.manifest_dir / name
                if self.resume:
                    dropped += drop_unsaved(log, self.initial_opt_step, self.stamp.file)
                    with log.open('a'): pass
                else:
                    files.write_text(log, '')

            if dropped: self.callback(progress.Progress(warning =
                f'Set aside {dropped} log row(s) past opt step {self.initial_opt_step}, which the checkpoint does not hold. '
                f'The logs as they were are the *_old_{self.stamp.file}.jsonl files in {self.manifest_dir}'
            ))

            # a record left by an earlier run of this name would let a resume replace that run's best
            if not self.resume: (self.manifest_dir / 'best.json').unlink(missing_ok = True)

            self.write_manifest()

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
                interrupts.restore(handlers)

                # one that came while the record was written would be lost, and a sweep would carry on
                if self.interrupted:
                    # the interrupt takes the place of an error on its way out, so that is reported first
                    if isinstance(error := sys.exception(), Exception):
                        self.callback(progress.Progress(warning = f'The run also failed: {check.describe(error)}'))

                    raise KeyboardInterrupt

        return self.model

def inspect(path: types.FilePath) -> dict[str, Any]:
    model, config = checkpoint.load(path)

    summary = {
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'param_count': model.count(),
        'config': checkpoint.validate_config(config).dump(),
        'run': None
    }

    with validation.from_file(records.manifest_dir(path) / 'manifest.json'): data = records.read_manifest(path)

    if data is not None:
        summary['run'] = {
            'status': data['run'].get('status'),
            'seed': data['training'].get('init_seed'),
            'completed': data['progress'].get('completed')
        }

    # a kept best has no manifest, and what its owner's last scores say is not about these weights
    elif owner := records.kept_by(path):
        try: best = records.kept_record(owner) or {}
        except errors.TMTError: best = {}

        summary['kept_best_of'] = {'checkpoint': str(owner), 'bpb': best.get('bpb'), 'opt_step': best.get('opt_step')}

    return summary
