from __future__ import annotations

from tmt.model import model, tokenizers

from tmt.runtime import benchmark, check, checkpoint

from tmt.util import validation, files, configs, progress, environment, interrupts
from tmt.util.base import types, texts, errors

import mlx.core as mx

from pathlib import Path
from typing import Any, Iterable, NamedTuple

import hashlib
import itertools
import json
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
    if (source := settings_source(path)) is None: return {}

    with validation.from_file(manifest_dir(source) / 'manifest.json'):
        return manifest_settings(read_manifest(source), keep_best = source == Path(path))

def recorded_data(path: types.FilePath) -> list[str]:
    '''The data files of the checkpoint's last run.'''
    if (source := settings_source(path)) is None: return []

    with validation.from_file(manifest_dir(source) / 'manifest.json'):
        data = read_manifest(source).get('data', {})
        validation.instance(data, dict, 'manifest.data')

        for role, entry in data.items():
            validation.instance(entry, dict, f'manifest.data.{role}')
            validation.instance(entry.get('files'), list, f'manifest.data.{role}.files')
            for file in entry['files']: validation.instance(file, str, f'manifest.data.{role}.files')

        return [file for entry in data.values() for file in entry['files']]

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
    '''Adds the training that reached `end`, joined to the segment before it if only the step differs.'''
    last = lineage[-1] if lineage else {'end': 0}
    if end == last['end']: return lineage

    segment = {'data': data, 'sources': sources, 'end': end}

    if asked: segment['asked'] = asked
    elif {**last, 'end': end} == segment: lineage = lineage[:-1]

    return [*lineage, segment]

class Inherited(NamedTuple):
    '''What a resume carries forward from the last manifest, None where that does not say.'''
    init_seed: int | None = None
    lineage: Lineage | None = None

def inherited(path: types.FilePath, opt_step: int) -> Inherited:
    if (source := settings_source(path)) is None: return Inherited()

    # a damaged manifest must not stop a resume that takes nothing else from it
    try:
        training = read_manifest(source)['training']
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

        self.tokenizer = tokenizer_hash(self.model.tokenizer.mergelist())
        self.environment = environment.record(model.classes(self.config), [*self.files.filenames(), *self.eval_files.filenames()])
        self.eval_identity = environment.data_identity(self.eval_files.filenames(), self.environment['data'], self.max_bytes)
        # sorted, since the seed shuffles the files
        self.train_identity = environment.data_identity(sorted(self.files.filenames()), self.environment['data'])

        # the kept best, checked before anything is written

        self.checkpoint = Path(path)
        self.manifest_dir = manifest_dir(self.checkpoint)
        self.inherited = inherited(self.checkpoint, self.opt_step) if resume else Inherited(seed, [])

        self.keep_best = keep_best
        self.best_path = best_path(self.checkpoint)
        self.best = self.recorded_best() if keep_best else None

        self.owner = kept_by(self.checkpoint) if resume else None
        if self.owner is not None and (manifest_dir(self.owner) / 'best.json').is_file():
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

        best = kept_record(self.checkpoint) if self.resume else None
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
        stale = manifest_dir(self.best_path) / 'manifest.json'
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
        if self.owner is not None: (manifest_dir(self.owner) / 'best.json').unlink(missing_ok = True)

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

    if (data := read_manifest(path)) is not None:
        summary['run'] = {
            'status': data['run'].get('status'),
            'seed': data['training'].get('init_seed'),
            'completed': data['progress'].get('completed')
        }

    # a kept best has no manifest, and what its owner's last scores say is not about these weights
    elif owner := kept_by(path):
        try: best = kept_record(owner) or {}
        except errors.TMTError: best = {}

        summary['kept_best_of'] = {'checkpoint': str(owner), 'bpb': best.get('bpb'), 'opt_step': best.get('opt_step')}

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
    opt_step: int | None = None  # of the weights that were scored

def sweep_candidate(
    index: int, seed: int, paths: list[configs.SettingPath], values: tuple[Any, ...], config: configs.Config
) -> SweepCandidate:
    overrides = dict(zip(paths, values))
    run_seed = overrides.pop(('seed', ), seed)

    return SweepCandidate(index, run_seed, configs.override(config, overrides))

def candidate_path(output: Path, name: str, index: int) -> Path:
    run = f'{name}_{index:04d}'
    return output / run / f'{run}.safetensors'

def sweep_run(
    candidate: SweepCandidate, output: Path, name: str,
    data: checkpoint.ByteFiles, eval_data: checkpoint.ByteFiles, dev_data: checkpoint.ByteFiles,

    updates: int, intervals: configs.Intervals, sampling: configs.Sampling, max_bytes: int,
    callback: progress.Callback = progress.ignore, merges: tokenizers.Merges | None = None,
    time_limit: float | None = None
) -> SweepRun:
    checkpoint_dir = candidate_path(output, name, candidate.index)

    folder = manifest_dir(checkpoint_dir)
    folder.mkdir(parents = True, exist_ok = True)
    files.write_json(folder / 'model.json', checkpoint.validate_config(candidate.config).dump())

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
    return SweepRun(model, checkpoint_dir, score, training.opt_step)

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
            'checkpoint': str(run.checkpoint.resolve()),
            'opt_step': run.opt_step
        }
    }

def sweep_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    '''The row with the lowest dev bpb. A NaN score cannot win.'''
    # rows read back from results.jsonl hold NaN as None
    scored = [row for row in rows if isinstance(score := row['eval']['full']['bpb'], float) and math.isfinite(score)]
    return min(scored, key = lambda row: row['eval']['full']['bpb'], default = None)

def tokenizer_hash(merges: tokenizers.Merges | None) -> str | None:
    return None if merges is None else hashlib.sha256(json.dumps(merges).encode()).hexdigest()

def read_sweep(output: Path) -> dict[str, Any]:
    with validation.from_file(output / 'sweep.json'):
        recorded = files.read_json(output / 'sweep.json')
        validation.instance(recorded, dict, 'sweep.json')
        for key in ('model', 'training', 'data'): validation.instance(recorded.get(key), dict, f'sweep.json {key}')

    validation.require(
        'name' in recorded and 'environment' in recorded,
        f'The sweep in {texts.escape(output)} was made by an older tmt and cannot be resumed'
    )

    with validation.from_file(output / 'sweep.json'): check_sweep_contents(recorded)

    return recorded

def check_sweep_contents(recorded: dict[str, Any]) -> None:
    '''The nested values a resume reads, each checked so that a damaged one is named rather than crashed on.'''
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

def recorded_sweep_settings(output: types.FilePath) -> dict[str, Any]:
    output = Path(output)
    if not (output / 'sweep.json').is_file(): return {}  # the resume itself reports the missing file

    recorded = read_sweep(output)
    with validation.from_file(output / 'sweep.json'): return recorded_reporting(recorded, 'sweep.json')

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

    old, new = recorded['environment'], expected['environment']

    for role, flag in (('train', '--data'), ('eval', '--eval-data'), ('dev', '--dev-data')):
        was, now = (
            environment.data_identity(record['data'][role]['files'], made['data'])
            for record, made in ((recorded, old), (expected, new))
        )
        if was != now: differing.append(f'{flag} files')

    differing += [f'the code of {name}' for name, value in new['sources'].items() if old['sources'].get(name) != value]

    return differing

def finished_rows(output: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    '''The candidates a sweep folder already holds, once its settings are known to match this sweep's.'''
    validation.path_file(output / 'sweep.json')

    expected = json.loads(json.dumps(expected))  # compare as written
    differing = sweep_differences(read_sweep(output), expected)
    validation.require(
        not differing,
        lambda: f'--resume needs the settings of the sweep in {texts.escape(output)}, but these differ: {texts.escape(', '.join(differing))}'
    )

    rows = files.read_jsonl(output / 'results.jsonl')
    validation.require(
        all(
            isinstance(row.get('run'), dict) and isinstance(row['run'].get('index'), int) and row['run']['index'] > 0
            and isinstance(row.get('training'), dict) and 'model' in row
            and isinstance(score := row.get('eval'), dict) and isinstance(score.get('full'), dict)
            and isinstance(score['full'].get('bpb', ''), float | int | None)
            for row in rows
        ),
        f'results.jsonl in {texts.escape(output)} has rows that are not sweep results'
    )

    return rows

class NumberedSweep(NamedTuple):
    candidates: list[SweepCandidate]
    labels: list[str]
    finished: list[dict[str, Any]]  # the rows that belong to a candidate

def number_as_recorded(candidates: list[SweepCandidate], labels: list[str], rows: list[dict[str, Any]]) -> NumberedSweep:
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
        (candidate._replace(index = next(free) if index is None else index), label)
        for candidate, label, index in zip(candidates, labels, indexes)
    ]
    numbered.sort(key = lambda pair: pair[0].index)

    return NumberedSweep(
        [candidate for candidate, _ in numbered], [label for _, label in numbered],
        [row for row in rows if not any(row is other for other in unmatched)]  # a duplicate equals its original
    )

class SweepPlan(NamedTuple):
    '''Everything a sweep works out, and checks, before it writes anything.'''
    config: configs.Config
    grid: configs.Grid

    candidates: list[SweepCandidate]
    labels: list[str]           # each candidate's swept settings
    params: list[int | None]
    errors: list[str | None]    # why a candidate failed its preflight
    warnings: list[str | None]  # what one that passed it warned about
    finished: list[dict[str, Any]]  # results a resumed sweep already has
    made_with: dict[str, Any]   # the code and data behind the sweep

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

    if not resume:
        validation.expectall([
            lambda: validation.path_notexists(output),
            lambda: validation.path_empty(output)
        ], or_gate = True, msg = f'Sweep output folder \'{texts.escape(output)}\' is non-empty, choose a different folder or --resume it')

    if ('seed', ) in axes:
        callback(progress.Progress(warning = f'SEED {seed} is unused, the grid lists seeds {axes[('seed', )]}'))

    for setting in dict.fromkeys(entry.partition('=')[0] for entry in overrides):
        if tuple(setting.split('.')) in axes:
            callback(progress.Progress(warning = f'--set {setting} has no effect, the grid lists that setting'))

    combinations = list(itertools.product(*(axes[path] for path in paths)))
    candidates = [sweep_candidate(index, seed, paths, values, config) for index, values in enumerate(combinations, 1)]

    varied = [index for index, path in enumerate(paths) if len(axes[path]) > 1 and path != ('seed', )]
    labels = [', '.join(f'{'.'.join(paths[i])}={json.dumps(values[i])}' for i in varied) for values in combinations]

    used = {key: cls for candidate in candidates for key, cls in model.classes(candidate.config).items()}
    made_with = environment.record(used, [path for each in (train_files, eval_files, dev_files) for path in each.filenames()])

    finished = []
    if resume:
        rows = finished_rows(output, sweep_manifest(
            config, grid,
            train_files, eval_files, dev_files,
            seed, updates, intervals, sampling, max_bytes,
            0, 0, '', '', '', '', name, tokenizer_hash(merges), made_with, training_options(False, time_limit)
        ))
        candidates, labels, finished = number_as_recorded(candidates, labels, rows)

        for row in finished:  # the folder may have moved since these were written
            row['run']['checkpoint'] = str(candidate_path(output, name, row['run']['index']).resolve())

    held = [list(files_.get(max_bytes)) for files_ in (eval_files, dev_files)]
    params: list[int | None] = []
    errors: list[str | None] = []
    warnings: list[str | None] = []

    done_indexes = {row['run']['index'] for row in finished}

    for done, candidate in enumerate(candidates):
        callback(progress.Progress('preflight', progress.Count('candidate', done, len(candidates))))

        if candidate.index in done_indexes:
            params.append(None)
            errors.append(None)
            warnings.append(None)
            continue

        found: list[str] = []
        try:
            params.append(check.preflight(candidate.config, merges, candidate.seed, held, found.append))
            errors.append(None)

        except Exception as error:
            params.append(None)
            errors.append(check.describe(error))

        # one line for each candidate: every gradient usually goes with the loss
        warnings.append(found[0] if found else None)
        if found: callback(progress.Progress(warning = f'{describe_candidate(labels[done], candidate.seed)} preflight: {found[0]}'))

    return SweepPlan(config, grid, candidates, labels, params, errors, warnings, finished, made_with, train_files, eval_files, dev_files, output)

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
        if extra := len(files.read_jsonl(output / 'results.jsonl')) - len(rows):
            callback(progress.Progress(warning = f'Removing {extra} repeated row(s) from results.jsonl'))

        files.write_jsonl(output / 'results.jsonl', rows)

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
            name, tokenizer_hash(merges), plan.made_with, training_options(False, time_limit)
        ))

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
