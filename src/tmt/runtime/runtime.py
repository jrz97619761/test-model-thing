from __future__ import annotations

import tmt.model.model as model
import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers

import tmt.runtime.checkpoint as checkpoint
import tmt.runtime.benchmark as benchmark
import tmt.util.validation as validation

import mlx.core as mx

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import itertools
import math
import time
import threading
import signal

# util

def sample(model: model.Model, prompt: str, steps: int, seed: int):
    validation.seed(seed, 'sampling seed')
    snapshot = model.snapshot()

    try:
        model.reset()
        for token in model.tokenizer.encode(prompt.encode('utf-8')):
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

def generate(model: model.Model, prompt: str, steps: int, seed: int, temp: float = -1.0):
    validation.seed(seed)
    validation.finite(temp, 'temperature')
    validation.positive(temp, 'temperature', strict = False)

    validation.require(prompt, 'prompt cannot be empty')
    validation.require(steps >= 0, 'cannot have negative generation length')

    model.reset()
    if temp >= 0.0: model.config['temp'] = temp

    generated = bytearray()
    with checkpoint.preserve_seed():
        mx.random.seed(seed)

        for token in model.tokenizer.encode(prompt.encode('utf-8')):
            _, (logits, _) = model.step(mx.array(token), frozen = True)

        for _ in range(steps):
            token = int(model.sample(logits).item())
            if token == 256: break

            generated.extend(model.tokenizer.decode(token)[:steps - len(generated)])
            _, (logits, _) = model.step(mx.array(token), frozen = True)

    return bytes(generated)

# training run

def run_manifest(
    config: blocks.Config,
    train_files: checkpoint.ByteFiles, eval_files: checkpoint.ByteFiles,

    seed: int, updates: int, resume: bool,
    intervals: tuple[int, int, int, int], sampling: tuple[str, int, int], max_bytes: int,
    
    completed: int, initial_opt_step: int, opt_step: int,
    start: str, checkpoint_path: str, status: str, error_type: str, error_msg: str,
    batch: int = 1
) -> dict[str, Any]:
    log_interval, save_interval, eval_interval, sample_interval = intervals
    sample_prompt, sample_seed, sample_length = sampling
    
    return {
        'model': checkpoint.group_config(config),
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
            'batch': batch,
            'resume': resume,
        },
        'intervals': {
            'log': log_interval,
            'save': save_interval,
            'eval': eval_interval,
            'sample': sample_interval
        },
        'sampling': {
            'prompt': sample_prompt,
            'seed': sample_seed,
            'length': sample_length
        },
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
    @staticmethod
    def select(data: validation.FilePath | checkpoint.ByteFiles) -> checkpoint.ByteFiles:
        # a glob is expanded now; an already expanded selection is reused as is
        if isinstance(data, (str, os.PathLike)): return checkpoint.ByteFiles(data)
        return data.copy()

    def __init__(
            self,
            path: validation.FilePath, data: validation.FilePath | checkpoint.ByteFiles, eval_data: validation.FilePath | checkpoint.ByteFiles,
            config: blocks.Config | None, merges: tokenizers.Merges | None, seed: int, updates: int,
            intervals: tuple[int, int, int, int], sampling: tuple[str, int, int],
            resume: bool = False, max_bytes: int = -1, new: bool = False, batch: int = 1
        ):
        TrainingRun.validate(seed, updates, intervals, sampling, batch)

        # options

        self.path = path
        self.seed = seed
        self.updates = updates
        self.batch = batch

        self.log_interval, self.save_interval, self.eval_interval, self.sample_interval = intervals
        self.sample_prompt, self.sample_seed, self.sample_length = sampling

        self.resume = resume
        self.max_bytes = max_bytes

        # file handling

        self.files = TrainingRun.select(data).shuffle(self.seed)
        self.eval_files = TrainingRun.select(eval_data)

        if resume: self.model, self.config = checkpoint.load(self.path)
        else:
            validation.require(config is not None, 'empty config upon initializing new model')
            checkpoint.validate_config(config)

            with checkpoint.preserve_seed():
                checkpoint.seed(self.seed)
                self.model = model.Model(config, merges)
                self.config = config

        self.eval_files.validate(self.max_bytes, self.model.tokenizer)

        if self.batch > 1: validate_batched({type(block) for block in self.model.blocks}, {type(self.model.loss)})

        # directories

        self.checkpoint = Path(path)
        self.checkpoint.parent.mkdir(parents = True, exist_ok = True)

        self.manifest_dir = self.checkpoint.parent / 'manifest' / self.checkpoint.name.removesuffix('.safetensors')
        self.manifest_dir.mkdir(parents = True, exist_ok = True)

        self.sample_dir = self.manifest_dir / 'samples' / checkpoint.stamp('file')

        # progress

        self.completed = self.logged = self.evaluated = 0
        self.saved = False
        self.initial_opt_step = self.opt_step

        self.loss = self.loss_sum = 0.0
        self.nll_sum = 0.0
        self.nll_bytes = 0
        self.loss_components = {}

        self.stamp = (checkpoint.stamp('iso'), checkpoint.stamp('file'))
        self.start = self.last_report = time.perf_counter()

        self.status = 'running'
        self.error_type = self.error_msg = ''

        self.interrupted = False

    @property
    def opt_step(self) -> int: return int(self.model.optimizer.opt.state['step'].item())

    @staticmethod
    def validate(
        seed: int, updates: int, intervals: tuple[int, int, int, int], sampling: tuple[str, int, int],
        batch: int = 1
    ):
        validation.seed(seed)
        validation.instance(batch, int, 'batch')
        validation.positive(batch, 'batch')
        validation.seed(sampling[1])
        validation.require(sampling[0], 'sample prompt is empty')

        for name, value in zip(
            ('updates', 'sample_length', 'log_interval', 'save_interval', 'eval_interval', 'sample_interval'),
            (updates, sampling[2], *intervals)
        ): validation.positive(value, name)

    # logging and saving

    def report(self, file: str, data: dict[str, Any]) -> dict[str, Any]:
        checkpoint.append_jsonl(self.manifest_dir / file, {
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
        sampled = sample(self.model, self.sample_prompt, self.sample_length, self.sample_seed)
        step = self.opt_step

        self.sample_dir.mkdir(parents = True, exist_ok = True)

        destination = self.sample_dir / f'step_{step:012d}.bin'
        destination.write_bytes(sampled)

        self.report('samples.jsonl', {
            'prompt': self.sample_prompt,
            'seed': self.sample_seed,
            'length': len(sampled),

            'path': str(destination.resolve())
        })

    def report_eval(self) -> None:
        bpb = benchmark.bpb_score(self.model, list(self.eval_files.get(self.max_bytes)))
        self.report('eval.jsonl', bpb)

        self.evaluated = self.completed

    def save(self) -> None:
        checkpoint.save(self.checkpoint, self.model, self.config, self.model.tokenizer.mergelist())
        self.saved = True

        checkpoint.write_json(self.manifest_dir / 'manifest.json', run_manifest(
            self.config, self.files, self.eval_files,
            self.seed, self.updates, self.resume,

            (self.log_interval, self.save_interval, self.eval_interval, self.sample_interval),
            (self.sample_prompt, self.sample_seed, self.sample_length),

            self.max_bytes, self.completed, self.initial_opt_step, self.opt_step,
            self.stamp[0], str(self.checkpoint.resolve()),
            self.status, self.error_type, self.error_msg, self.batch
        ))

    # training

    def check_interrupt(self) -> None:
        if self.interrupted:
            self.save()
            raise KeyboardInterrupt

    def check_intervals(self) -> None:
        if self.completed % self.log_interval == 0: self.report_loss()
        if self.completed % self.eval_interval == 0: self.report_eval()
        if self.completed % self.sample_interval == 0: self.report_sample()
        if self.completed % self.save_interval == 0: self.save()

    def due(self, completed: int) -> bool:
        # whether recording update `completed` reports, evaluates, samples, saves, or ends training: each reads model state
        intervals = (self.log_interval, self.eval_interval, self.sample_interval, self.save_interval)
        return completed >= self.updates or any(completed % interval == 0 for interval in intervals)

    def record(self, loss: mx.array, components: dict[str, float], targets: list[tuple[int, float]]) -> None:
        self.tally(loss, components, targets)
        self.check_intervals()

    def tally(self, loss: mx.array, components: dict[str, float], targets: list[tuple[int, float]]) -> None:
        self.completed += 1

        self.loss = float(loss.item())
        self.loss_sum += self.loss

        for name, value in components.items():
            total = self.loss_components.get(name, 0.0)
            self.loss_components[name] = total + value

        name = self.model.loss.nll
        if name is not None and name in components:
            for target, nll in targets:
                if target == 256: continue
                self.nll_sum += nll
                self.nll_bytes += len(self.model.tokenizer.decode(target))

    @staticmethod
    def batch_results(update: tuple[Any, ...]) -> tuple[mx.array, dict[str, float], list[tuple[int, float]]]:
        loss, nll, terms, targets, pairs = update
        components = {name: float(value.item()) for name, value in terms.items()}
        return loss, components, [(target, value) for target, value, pair in zip(targets, nll.tolist(), pairs) if pair]

    def batch_pass(self) -> None:
        start = self.completed
        documents = (tokens for data in self.files.get() if (tokens := self.model.tokenizer.encode(data)))
        streams: list[Iterator[tuple[int, int]]] = [iter(())] * self.batch     # per row: (current, target) pairs

        # an update queued on the GPU whose results are not read yet. The next update is built and queued before they
        # are, so host work overlaps GPU work. The graph is built in the same order either way
        pending: tuple[Any, ...] | None = None

        self.model.reset()  # checkpoints saved during and after the pass hold reset single-stream block state
        self.model.batch_begin(self.batch)
        try:
            while True:
                # read the results first when recording them reads model state, or an interrupt will save
                if pending is not None and (self.interrupted or self.due(self.completed + 1)):
                    update, pending = pending, None
                    self.record(*self.batch_results(update))

                if self.completed + (pending is not None) >= self.updates: break
                if pending is None: self.check_interrupt()

                # a finished row resets and takes the next document; once none are left it idles, resetting every step
                pairs, resets = [], []
                for row, stream in enumerate(streams):
                    if (pair := next(stream, None)) is None:
                        tokens = next(documents, None)
                        streams[row] = iter(()) if tokens is None else zip(tokens, [*tokens[1:], 256])
                        pair = next(streams[row], None)
                        resets.append(row)
                    pairs.append(pair)

                if all(pair is None for pair in pairs): break
                self.model.batch_reset(resets)

                currents, targets = ([0 if pair is None else pair[i] for pair in pairs] for i in (0, 1))
                weights = [0.0 if pair is None else 1.0 for pair in pairs]

                previous, pending = pending, (*self.model.batch_dispatch(currents, targets, weights), targets, pairs)
                if previous is not None: self.record(*self.batch_results(previous))

            if pending is not None:
                update, pending = pending, None
                self.record(*self.batch_results(update))

        except BaseException:
            # a failure while building the next update still counts the queued one, as a sequential loop would have
            if pending is not None: self.tally(*self.batch_results(pending))
            raise

        finally: self.model.batch_end()

        self.check_interrupt()
        validation.require(self.completed != start, 'failed to locate valid training targets')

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
                loss, (_, _) = self.model.train_step((data[index], target, end), components)

                name = self.model.loss.nll
                self.record(loss, components, [(target, components[name])] if name in components else [])

                if self.completed >= self.updates: break
                
            if self.completed >= self.updates: break

        self.check_interrupt()
        validation.require(self.completed != start, 'failed to locate valid training targets')        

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
                (self.manifest_dir / 'manifest.json').rename(self.manifest_dir / f'manifest_old_{self.stamp[1]}.json')

            for name in ('loss.jsonl', 'samples.jsonl', 'eval.jsonl'):
                with open(self.manifest_dir / name, 'a' if self.resume else 'w'): pass

            checkpoint.write_json(self.manifest_dir / 'manifest.json', run_manifest(
                self.config, self.files, self.eval_files,
                self.seed, self.updates, self.resume,

                (self.log_interval, self.save_interval, self.eval_interval, self.sample_interval),
                (self.sample_prompt, self.sample_seed, self.sample_length),

                self.max_bytes, self.completed, self.initial_opt_step, self.opt_step,
                self.stamp[0], str(self.checkpoint.resolve()) if self.resume else None,
                self.status, self.error_type, self.error_msg, self.batch
            ))

            train_pass = self.batch_pass if self.batch > 1 else self.single_pass
            while self.completed < self.updates: train_pass()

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
                checkpoint.write_json(self.manifest_dir / 'manifest.json', run_manifest(
                    self.config, self.files, self.eval_files,
                    self.seed, self.updates, self.resume,

                    (self.log_interval, self.save_interval, self.eval_interval, self.sample_interval),
                    (self.sample_prompt, self.sample_seed, self.sample_length),

                    self.max_bytes, self.completed, self.initial_opt_step, self.opt_step,
                    self.stamp[0], str(self.checkpoint.resolve()) if self.resume or self.saved else None,
                    self.status, self.error_type, self.error_msg, self.batch
                ))

                if self.completed != self.logged: self.report_loss()

            finally:
                for signum, handler in handlers.items(): signal.signal(signum, handler)

        return self.model

def inspect(path: validation.FilePath) -> dict[str, Any]:
    model, config = checkpoint.load(path)

    summary = {
        'opt_step': int(model.optimizer.opt.state['step'].item()),
        'param_count': model.count(),
        'config': checkpoint.group_config(config),
        'run': None
    }

    manifest = Path(path).parent / 'manifest' / Path(path).name.removesuffix('.safetensors') / 'manifest.json'
    if manifest.is_file():
        data = checkpoint.read_json(manifest)
        validation.instance(data, dict, 'run manifest')
        for key in ('run', 'training', 'progress'): validation.instance(data.get(key), dict, f'run manifest -> {key}')

        summary['run'] = {
            'status': data['run'].get('status'),
            'seed': data['training'].get('seed'),
            'completed': data['progress'].get('completed')
        }

    return summary

def validate_batched(block_types: Iterable[type[blocks.Block]], loss_types: Iterable[type[blocks.Loss]]) -> None:
    for block in block_types:
        validation.require(
            all(getattr(block, name) is not getattr(blocks.Block, name) for name in blocks.BATCH_METHODS),
            f'block {block.__name__} does not support batched training'
        )

    for loss in loss_types:
        validation.require(loss.batch_loss is not blocks.Loss.batch_loss, f'loss {loss.__name__} does not support batched training')

# sweep run

def validate_grid(grid: Any, config: blocks.Config, batch: int = 1) -> None:
    validation.instance(grid, dict, 'sweep grid')
    checkpoint.validate_config(config)

    for key, axis in grid.items():
        validation.instance(key, str, 'sweep grid key')
        validation.require(key != 'tokenizer', 'sweep grid cannot set tokenizer, use train --bpe')

        validation.instance(axis, list, f'sweep grid axis {key!r}')
        validation.require(axis, f'sweep grid axis {key!r} must be nonempty')

        for value in axis:
            if key == 'seed': validation.seed(value, 'sweep grid seed')
            else:
                candidate = dict(config)
                candidate[key] = validation.tuplify(value)
                checkpoint.validate_config(candidate)

    # every candidate's block and loss, so a batched sweep fails before it writes any output
    if batch > 1:
        validate_batched(
            {blocks.BLOCKS[name] for name in grid.get('block', [config['block']])},
            {blocks.LOSSES[name] for name in grid.get('loss', [config['loss']])}
        )

def sweep_manifest(
    config: blocks.Config, grid: dict[str, list[Any]],
    train_files: checkpoint.ByteFiles, eval_files: checkpoint.ByteFiles, dev_files: checkpoint.ByteFiles,

    seed: int, updates: int, intervals: tuple[int, int, int, int], sampling: tuple[str, int, int], max_bytes: int,
    completed: int, current: int, start: str, status: str, error_type: str, error_msg: str,
    batch: int = 1
) -> dict[str, Any]:
    log_interval, save_interval, eval_interval, sample_interval = intervals
    sample_prompt, sample_seed, sample_length = sampling
    
    return {
        'model': checkpoint.group_config(config),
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
            'batch': batch
        },
        'intervals': {
            'log': log_interval,
            'save': save_interval,
            'eval': eval_interval,
            'sample': sample_interval
        },
        'sampling': {
            'prompt': sample_prompt,
            'seed': sample_seed,
            'length': sample_length
        },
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

type SweepCandidate = tuple[int, int, blocks.Config]
type SweepExecution = tuple[model.Model, Path, dict[str, Any]]

def sweep_candidate(index: int, seed: int, keys: list[str], values: tuple[Any, ...], config: blocks.Config) -> SweepCandidate:
    overrides = dict(zip(keys, values))
    run_seed = overrides.pop('seed', seed)

    run_config = dict(config)
    run_config.update({key: validation.tuplify(value) for key, value in overrides.items()})

    return (index, run_seed, run_config)

def sweep_run(
    candidate: SweepCandidate, output: Path, name: str,
    data: checkpoint.ByteFiles, eval_data: checkpoint.ByteFiles, dev_data: checkpoint.ByteFiles,

    updates: int, intervals: tuple[int, int, int, int], sampling: tuple[str, int, int], max_bytes: int,
    batch: int = 1
) -> SweepExecution:
    run_path = output / f'{name}_{candidate[0]:04d}'
    run_path.mkdir(parents = True, exist_ok = True)

    manifest_dir = run_path / 'manifest' / f'{name}_{candidate[0]:04d}'
    manifest_dir.mkdir(parents = True, exist_ok = True)
    checkpoint.write_json(manifest_dir / 'model.json', checkpoint.group_config(candidate[2]))

    checkpoint_dir = run_path / f'{name}_{candidate[0]:04d}.safetensors'

    model = TrainingRun(
        checkpoint_dir, data, eval_data,
        candidate[2], None, candidate[1],
        updates, intervals, sampling, False, max_bytes, batch = batch
    ).run()

    score = benchmark.bpb_score(model, list(dev_data.get(max_bytes)))
    return (model, checkpoint_dir, score)

def sweep_result(
    candidate: SweepCandidate, execution: SweepExecution,
    data: checkpoint.ByteFiles, dev_data: checkpoint.ByteFiles,
    updates: int, max_bytes: int, batch: int = 1
) -> dict[str, Any]:
    index, seed, config = candidate
    model, checkpoint_dir, score = execution

    return {
        'model': checkpoint.group_config(config),
        'param_count': model.count(),
        'data': {
            'train': {'glob': data.pattern},
            'dev': {'glob': dev_data.pattern, 'max_bytes': max_bytes}
        },
        'training': {
            'seed': seed,
            'updates': updates,
            'batch': batch
        },
        'eval': score,
        'run': {
            'index': index,
            'checkpoint': str(checkpoint_dir.resolve())
        }
    }

def sweep(
    data: validation.FilePath, eval_data: validation.FilePath, dev_data: validation.FilePath,
    grid_path: validation.FilePath, config_path: validation.FilePath, output_path: validation.FilePath,

    name: str, seed: int, updates: int, intervals: tuple[int, int, int, int], sampling: tuple[str, int, int],
    max_bytes: int = -1, batch: int = 1
) -> dict[str, Any]:    
    TrainingRun.validate(seed, updates, intervals, sampling, batch)
    validation.file_name(name)
    config = checkpoint.load_config(config_path)

    grid = checkpoint.read_json(grid_path)
    validate_grid(grid, config, batch)
    keys = list(grid)

    train_files = checkpoint.ByteFiles(data)
    eval_files = checkpoint.ByteFiles(eval_data).validate(max_bytes)
    dev_files = checkpoint.ByteFiles(dev_data).validate(max_bytes)

    output = Path(output_path)
    validation.require(
        not (output.exists() and any(output.iterdir())),
        f'sweep output folder {output} is not empty, choose a different output folder'
    )

    output.mkdir(parents = True, exist_ok = True)
    rows = []

    completed = current = 0

    start = checkpoint.stamp('iso')
    status = 'running'
    error_type = error_msg = ''

    checkpoint.write_json(output / 'sweep.json', sweep_manifest(
        config, grid,
        train_files, eval_files, dev_files,
        seed, updates, intervals, sampling, max_bytes,
        completed, current, start, status, error_type, error_msg, batch
    ))

    try:
        for index, values in enumerate(
            itertools.product(*(grid[key] for key in keys)), 1
        ):
            current = index
            candidate = sweep_candidate(index, seed, keys, values, config)

            run = sweep_run(
                candidate, output, name,
                train_files, eval_files, dev_files,
                updates, intervals, sampling, max_bytes, batch
            )

            row = sweep_result(candidate, run, train_files, dev_files, updates, max_bytes, batch)
            checkpoint.append_jsonl(output / 'results.jsonl', row)
            rows.append(row)

            completed += 1
            checkpoint.write_json(output / 'sweep.json', sweep_manifest(
                config, grid,
                train_files, eval_files, dev_files,
                seed, updates, intervals, sampling, max_bytes,
                completed, current, start, status, error_type, error_msg, batch
            ))

        status = 'complete'

    except KeyboardInterrupt:
        status = 'interrupted'
        raise

    except Exception as error:
        status = 'failed'

        error_type = type(error).__name__
        error_msg = str(error)

        raise

    finally:
        checkpoint.write_json(output / 'sweep.json', sweep_manifest(
            config, grid,
            train_files, eval_files, dev_files,
            seed, updates, intervals, sampling, max_bytes,
            completed, current, start, status, error_type, error_msg, batch
        ))

    return min(rows, key = lambda row: row['eval']['full']['bpb'])