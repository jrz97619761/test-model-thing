from __future__ import annotations
import itertools
import json
import math
import random
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from collections.abc import Callable

import mlx.core as mx
import pytest

import helpers.util as helpers

from tmt.runtime import checkpoint, report, runtime
from tmt.util.base.errors import TMTError
from tmt.util import files, configs, progress, validation, interrupts

type MakeRun = Callable[..., runtime.TrainingRun]

SAMPLING = configs.Sampling('A', 7, 2)

def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]

@pytest.fixture
def make_run(mock_workspace: helpers.MockWorkspace) -> MakeRun:
    def create(
        *, name: str = 'run', data: bytes = b'abcdef', updates: int = 3,
        intervals: tuple[int, ...] = (2, 100, 100, 100), resume: bool = False, seed: int = 11, max_bytes: int = 4,
        callback: progress.Callback = progress.ignore, held: str = 'held.bin', file: str = 'model', **options: Any
    ) -> runtime.TrainingRun:
        if not mock_workspace.exists('train.bin'): mock_workspace.write('train.bin', data)
        if not mock_workspace.exists('held.bin'): mock_workspace.write('held.bin', b'WXYZ')
        path = mock_workspace.get(f'{name}/{file}.safetensors')
        return runtime.TrainingRun(
            path, str(mock_workspace.get('train.bin')), str(mock_workspace.get(held)),
            None if resume else helpers.MockConfig().config,
            None, seed, updates, configs.Intervals(*intervals), SAMPLING, resume, max_bytes, callback, **options
        )

    return create

def manifest(run: runtime.TrainingRun) -> dict[str, Any]:
    return json.loads((run.manifest_dir / 'manifest.json').read_text())

def train_inputs(run: runtime.TrainingRun, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, bool]]:
    inputs_seen = []
    original = run.model.train_step

    def capture(inputs, metrics = None):
        inputs_seen.append(inputs)
        return original(inputs, metrics)

    with monkeypatch.context() as patch:
        patch.setattr(run.model, 'train_step', capture)
        run.run()

    return inputs_seen

def test_byte_pairs_resume_and_archives(
    make_run: MakeRun, monkeypatch: pytest.MonkeyPatch, model_snapshot: helpers.SnapshotModel
):
    first = make_run(data = bytes((0, 255, 65, 10)), updates = 4)
    seen = train_inputs(first, monkeypatch)
    assert seen == [(0, 255, False), (255, 65, False), (65, 10, False), (10, 256, True)]
    prior = manifest(first)
    prior_rows = rows(first.manifest_dir / 'loss.jsonl')
    reference = make_run(name = 'reference', updates = 4)
    reference.run()
    assert model_snapshot(first.model) == model_snapshot(reference.model)

    resumed = make_run(updates = 2, resume = True)
    seen_resume = train_inputs(resumed, monkeypatch)
    assert seen_resume == seen[:2]
    assert [json.loads(p.read_text()) for p in resumed.manifest_dir.glob('manifest_old_*.json')] == [prior]
    assert rows(resumed.manifest_dir / 'loss.jsonl')[:len(prior_rows)] == prior_rows
    assert manifest(resumed)['progress'] == {'completed': 2, 'opt': {'initial': 4, 'current': 6}}

def test_save_cadence_and_manifest(
    make_run: MakeRun, mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch
):
    run = make_run(updates = 5, intervals = (3, 2, 100, 100))
    records = []
    original_write = files.write_json
    def capture(path, value):
        if Path(path).name == 'manifest.json': records.append(value)
        return original_write(path, value)
    monkeypatch.setattr(files, 'write_json', capture)
    run.run()
    assert [(r['run']['status'], r['progress']['completed'], r['progress']['opt']['current']) for r in records] == [
        ('running', 0, 0), ('running', 2, 2), ('running', 4, 4), ('running', 5, 5), ('complete', 5, 5)]
    final = manifest(run)
    assert final == records[-1]
    # the run records the config its model holds, with core.vocab filled in from the tokenizer
    assert final['model'] == helpers.MockConfig().config.replace('core', vocab = 257).dump()
    assert final['intervals'] == {'log': 3, 'save': 2, 'eval': 100, 'sample': 100}
    assert final['sampling'] == {'prompt': 'A', 'seed': 7, 'length': 2}
    assert [segment['end'] for segment in final['training'].pop('lineage')] == [5]
    assert final['training'] == {'seed': 11, 'init_seed': 11, 'updates': 5, 'resume': False}
    assert final['data']['train']['files'] == [str(mock_workspace.resolve('train.bin'))]
    assert final['data']['eval']['files'] == [str(mock_workspace.resolve('held.bin'))]
    assert final['data']['eval']['max_bytes'] == 4
    assert datetime.fromisoformat(final['run']['start']).utcoffset() is not None
    assert final['run']['checkpoint'] == str(run.checkpoint.resolve())
    assert final['run']['error'] is None and run.checkpoint.is_file()

def test_resume_order_uses_local_seed(make_run: MakeRun, mock_workspace: helpers.MockWorkspace):
    run = make_run(updates = 1)
    run.run()
    mock_workspace.mkdir('files')
    for i in range(8): mock_workspace.write(f'files/{i}.bin', b'ab')
    expected = sorted(str(p) for p in mock_workspace.iterdir('files'))
    random.Random(19).shuffle(expected)
    state = random.getstate()
    try:
        for unrelated in (7, 37):
            random.seed(unrelated)
            before = random.getstate()
            resumed = runtime.TrainingRun(run.checkpoint, str(mock_workspace.get('files/*')), str(mock_workspace.get('held.bin')),
                                          None, None, 19, 1, configs.Intervals(2, 2, 2, 2), SAMPLING, True, 4)
            assert resumed.files.paths == expected
            assert resumed.files.filenames() == [str(Path(p).resolve()) for p in expected]
            assert random.getstate() == before
    finally:
        random.setstate(state)

def test_worker_thread_does_not_register_signals(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    run = make_run(updates = 1)
    def forbidden(*args): pytest.fail('worker registered signal handler')
    monkeypatch.setattr(signal, 'signal', forbidden)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run.run).result(timeout=30)
    assert run.opt_step == 1

@pytest.mark.parametrize(('error', 'resume'), [(OSError, False), (KeyboardInterrupt, True)], ids=['failure', 'interrupt'])
def test_failed_run_finalizes_progress(
    make_run: MakeRun, monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException], resume: bool
):
    if resume:
        initial = make_run(updates = 2)
        initial.run()
        saved = initial.checkpoint.read_bytes()
    run = make_run(updates = 3, resume = resume)
    original = run.model.train_step
    calls = 0
    def fail(inputs, metrics=None):
        nonlocal calls
        if calls == 1: raise error('injected update failure')
        calls += 1
        return original(inputs, metrics)
    monkeypatch.setattr(run.model, 'train_step', fail)
    handlers = [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]
    with pytest.raises(error): run.run()
    assert [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)] == handlers
    record = manifest(run)
    assert record['run']['status'] == ('interrupted' if resume else 'failed')
    assert record['run']['error'] == (None if resume else {'type': 'OSError', 'msg': 'injected update failure'})
    # nothing was saved, so the manifest is still about the weights the run started from, if any
    start = 2 if resume else 0
    assert record['progress'] == {'completed': 0, 'opt': {'initial': start, 'current': start}}
    assert record['run']['checkpoint'] == (str(run.checkpoint.resolve()) if resume else None)
    row = rows(run.manifest_dir / 'loss.jsonl')[-1]
    assert (row['completed'], row['opt_step'], row['interval']) == (1, 3 if resume else 1, 1)
    if resume: assert run.checkpoint.read_bytes() == saved
    else: assert not run.checkpoint.exists()

def test_empty_and_one_byte_documents(
    make_run: MakeRun, mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch
):
    empty = make_run(data = b'', updates = 1)
    with pytest.raises(TMTError, match = 'Failed to locate valid training targets'): empty.run()
    assert manifest(empty)['run']['status'] == 'failed'
    assert manifest(empty)['progress']['completed'] == 0
    assert not empty.checkpoint.exists()
    mock_workspace.write('train.bin', b'x')
    single = make_run(name = 'single', updates = 1)
    assert train_inputs(single, monkeypatch) == [(120, 256, True)]
    assert single.opt_step == 1

def test_actions_follow_each_update(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    run = make_run(updates = 2, intervals = (1, 1, 1, 1))
    events = []
    for name in ('report_loss', 'report_eval', 'report_sample', 'save'):
        original = getattr(run, name)
        def capture(original=original, name=name):
            events.append((name, run.completed, run.opt_step))
            return original()
        monkeypatch.setattr(run, name, capture)
    run.run()
    for step in (1, 2):
        assert {(name, completed, opt) for name, completed, opt in events if completed == step} >= {
            (name, step, step) for name in ('report_loss', 'report_eval', 'report_sample', 'save')}
    assert max(i for i, e in enumerate(events) if e[1] == 1) < min(i for i, e in enumerate(events) if e[1] == 2)

def test_sampling_and_evaluation_schedule_preserve_training(make_run: MakeRun, model_snapshot: helpers.SnapshotModel):
    monitored = make_run(updates = 3, intervals = (10, 100, 2, 2))
    plain = make_run(name = 'plain', updates = 3, intervals = (10, 100, 100, 100))
    monitored.run(); plain.run()
    assert model_snapshot(monitored.model) == model_snapshot(plain.model)
    samples = rows(monitored.manifest_dir / 'samples.jsonl')
    assert [(r['completed'], r['opt_step']) for r in samples] == [(2, 2)]
    assert samples[0]['prompt'] == 'A' and samples[0]['seed'] == 7
    assert len(Path(samples[0]['path']).read_bytes()) == samples[0]['length'] <= 2
    evaluations = rows(monitored.manifest_dir / 'eval.jsonl')
    assert [r['completed'] for r in evaluations] == [2, 3]
    direct = runtime.benchmark.bpb_score(monitored.model, [b'WXYZ'])
    assert evaluations[-1]['full']['bpb'] == pytest.approx(direct['full']['bpb'])
    resumed = make_run(updates = 1, intervals = (10, 100, 1, 1), resume = True)
    resumed.run()
    assert [(r['completed'], r['opt_step']) for r in rows(resumed.manifest_dir / 'samples.jsonl')] == [(2, 2), (1, 4)]
    assert [r['completed'] for r in rows(resumed.manifest_dir / 'eval.jsonl')] == [2, 3, 1]

def test_failed_run_records_plain_error(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    run = make_run()
    monkeypatch.setattr(run.model, 'train_step', lambda *args, **kwargs: validation.positive(-1, 'Loss'))

    with pytest.raises(TMTError): run.run()
    assert manifest(run)['run']['error'] == {
        'type': 'TMTError', 'msg': 'Expected positive number > 0 for Loss, instead of nonpositive number -1'
    }

@pytest.mark.parametrize(('seed', 'updates', 'intervals', 'sampling'), [
    (-1, 1, (1, 1, 1, 1), ('A', 7, 1)),
    (2**64, 1, (1, 1, 1, 1), ('A', 7, 1)),
    (11, 1, (1, 1, 1, 1), ('A', -1, 1)),
    (11, 1, (1, 1, 1, 1), ('', 7, 1)),
    (11, 1, (1, 1, 1, 1), ('\udcff', 7, 1)),
    (11, 0, (1, 1, 1, 1), ('A', 7, 1)),
    (11, 1, (1, 1, 1, 1), ('A', 7, 0)),
    *[(11, 1, tuple(0 if i == j else 1 for i in range(4)), ('A', 7, 1)) for j in range(4)],
], ids=['seed-low', 'seed-high', 'sample-seed', 'prompt', 'prompt-utf8', 'updates', 'length', 'log', 'save', 'eval', 'sample'])
def test_training_validation_before_file_work(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: int, updates: int, intervals: tuple[int, ...], sampling: tuple[str, int, int]
):
    monkeypatch.setattr(checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(TMTError):
        runtime.TrainingRun(mock_workspace.get(mock_workspace.checkpoint), 'missing', 'missing', None, None,
                            seed, updates, configs.Intervals(*intervals), configs.Sampling(*sampling))
    assert not list(mock_workspace.iterdir())

@pytest.mark.parametrize('time_limit', [0, -1.0, math.inf, math.nan])
def test_training_refuses_a_time_limit(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    time_limit: float
):
    monkeypatch.setattr(checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(TMTError, match = 'Time limit'):
        runtime.TrainingRun(
            mock_workspace.get(mock_workspace.checkpoint), 'missing', 'missing', None, None,
            11, 1, configs.Intervals(1, 1, 1, 1), SAMPLING, time_limit = time_limit
        )

@pytest.mark.parametrize(('held', 'merges', 'max_bytes', 'message'), [
    (b'WXYZ', None, 1, r"Expected positive number > 0 for Byte documents \(eval glob '.*held.bin', byte budget 1\)"),
    (b'AB', [[65, 66]], 2, r"Eval glob '.*held.bin' has no next-token target within the byte budget 2 after tokenization"),
], ids = ['byte', 'bpe'])
def test_eval_budget_without_target_before_folders(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    held: bytes, merges: list[list[int]] | None, max_bytes: int, message: str
):
    mock_workspace.write('train.bin', b'ABABC')
    mock_workspace.write('held.bin', held)
    if merges is None: monkeypatch.setattr(runtime.model, 'Model', forbid_call)
    path = mock_workspace.get('runs/r/model.safetensors')
    with pytest.raises(TMTError, match = message):
        runtime.TrainingRun(
            path, str(mock_workspace.get('train.bin')), str(mock_workspace.get('held.bin')), helpers.MockConfig().config, merges, 11, 1,
            configs.Intervals(1, 1, 1, 1), configs.Sampling('A', 1, 2), max_bytes = max_bytes
        )
    assert not mock_workspace.exists('runs')

@pytest.mark.parametrize('phase', ['prompt', 'sample', 'eval'])
def test_interrupt_cuts_a_sample_or_eval_short(
    make_run: MakeRun, mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, phase: str
):
    mock_workspace.write('held.bin', b'WXYZ' * 20)
    training = make_run(updates = 1, intervals = (100, 100, 1 if phase == 'eval' else 100, 100 if phase == 'eval' else 1), max_bytes = 80)
    training.sampling = SAMPLING._replace(prompt = 'A' * (50 if phase == 'prompt' else 1), length = 50)
    monkeypatch.setattr(training.model, 'sample', lambda logits, key = None: mx.array(65))
    original = training.model.step
    frozen_steps = 0

    def interrupt(*args, **kwargs):
        nonlocal frozen_steps
        if kwargs.get('frozen'):
            frozen_steps += 1
            if frozen_steps == 1: signal.raise_signal(signal.SIGINT)

        return original(*args, **kwargs)

    monkeypatch.setattr(training.model, 'step', interrupt)
    with pytest.raises(KeyboardInterrupt): training.run()

    # the step or two that were under way finish, the rest are dropped
    assert frozen_steps <= 2
    assert training.saved_step == 1 and manifest(training)['run']['status'] == 'interrupted'

@pytest.mark.parametrize('failing', ['save', 'record'])
def test_interrupt_does_not_hide_a_failure(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch, failing: str):
    events = []
    training = make_run(updates = 3, callback = events.append)
    original_step, original_record = training.model.train_step, training.write_manifest

    def interrupt(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return original_step(*args, **kwargs)

    def full(*_) -> None: raise OSError(28, 'No space left on device')

    def record():
        if training.status == 'interrupted': full()
        original_record()

    monkeypatch.setattr(training.model, 'train_step', interrupt)
    if failing == 'save': monkeypatch.setattr(checkpoint, 'save', full)
    else: monkeypatch.setattr(training, 'write_manifest', record)

    # still an interrupt, so that a sweep stops
    with pytest.raises(KeyboardInterrupt): training.run()

    warnings = [event.warning for event in events if event.warning]
    assert len(warnings) == 1 and 'No space left on device' in warnings[0]

def test_interrupt_while_the_record_is_written_is_not_lost(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    training = make_run(updates = 1)
    original = training.write_manifest

    def interrupt():
        if training.status == 'complete': signal.raise_signal(signal.SIGINT)
        original()

    monkeypatch.setattr(training, 'write_manifest', interrupt)
    with pytest.raises(KeyboardInterrupt): training.run()

    assert manifest(training)['run']['status'] == 'complete'

@pytest.mark.parametrize(('name', 'kept'), [
    ('SIGINT', False), ('SIGTERM', False), ('SIGHUP', True),
])
def test_ignored_signals(name: str, kept: bool):
    signum = getattr(signal, name)
    previous = signal.signal(signum, signal.SIG_IGN)
    handler = lambda *_: None

    try:
        installed = interrupts.install(handler)
        # nohup ignores a closed terminal, and that stays
        assert signal.getsignal(signum) is (signal.SIG_IGN if kept else handler)

        interrupts.restore(installed)
        assert signal.getsignal(signum) is signal.SIG_IGN

    finally: signal.signal(signum, previous)

@pytest.mark.parametrize('resume', [False, True], ids = ['fresh', 'resume'])
@pytest.mark.parametrize('phase', ['update', 'sample', 'eval', 'save'])
def test_interrupt_saves_completed_update(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel,
    model_snapshot: helpers.SnapshotModel, assert_snapshots_match: helpers.AssertSnapshots,
    resume: bool, phase: str
):
    train = mock_workspace.get('train.bin')
    held = mock_workspace.get('eval.bin')
    for name in ('train.bin', 'eval.bin'): mock_workspace.write(name, b'ABC')
    saved = mock_workspace.get(mock_workspace.checkpoint)
    expected = model_create()
    if resume:
        expected.train_step((65, 66, False))
        checkpoint.save(saved, expected, expected.config, None)
        expected.reset()
    expected.train_step((65, 66, False))

    events = []
    intervals = configs.Intervals(5, 1 if phase == 'save' else 5, 1 if phase == 'eval' else 5, 1 if phase == 'sample' else 5)
    training = runtime.TrainingRun(
        saved, str(train), str(held), None if resume else helpers.MockConfig().config, None, 11, 3,
        intervals, SAMPLING._replace(seed = 11, length = 1), resume = resume, max_bytes = 8,
        callback = events.append
    )
    target, name = {
        'update': (training.model, 'train_step'), 'sample': (training, 'report_sample'),
        'eval': (training, 'report_eval'), 'save': (training, 'save')
    }[phase]
    original = getattr(target, name)
    interrupted = False

    def trigger(*args, **kwargs):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            signal.raise_signal(signal.SIGINT)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, trigger)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(KeyboardInterrupt): training.run()
    assert interrupted
    assert events[-1].phase == 'interrupted, saving'
    assert all(signal.getsignal(sig) is handler for sig, handler in handlers.items())

    manifest = json.loads(mock_workspace.read('manifest/model/manifest.json'))
    assert manifest['run']['status'] == 'interrupted'
    step = 2 if resume else 1
    assert manifest['progress'] == {'completed': 1, 'opt': {'initial': step - 1, 'current': step}}
    losses = [json.loads(line) for line in mock_workspace.read('manifest/model/loss.jsonl').splitlines()]
    assert [row['opt_step'] for row in losses] == [step]
    loaded, _ = checkpoint.load(saved)
    assert_snapshots_match(model_snapshot(loaded), model_snapshot(expected))

@pytest.mark.parametrize(('docs', 'merges', 'updates', 'scored_bytes', 'targets'), [
    ([b'ABCD', b'EFG'], None, 7, 5, None),
    ([b'ABABC'], [[65, 66]], 3, 3, [257, 67, 256]),
], ids = ['byte', 'bpe'])
def test_train_bpb(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    docs: list[bytes], merges: list[list[int]] | None, updates: int, scored_bytes: int,
    targets: list[int] | None
):
    for role in ('train', 'eval'): mock_workspace.mkdir(role)
    for i, doc in enumerate(docs): mock_workspace.write(f'train/{i:03d}.bin', doc)
    mock_workspace.write('eval/a.bin', b'ABC')
    path = mock_workspace.get('runs/r/model.safetensors')

    training = runtime.TrainingRun(
        path, str(mock_workspace.get('train/*')), str(mock_workspace.get('eval/*')), helpers.MockConfig().config, merges, 11, updates,
        configs.Intervals(updates, 10_000, 10_000, 10_000), configs.Sampling('A', 1, 4), max_bytes = 64
    )

    calls = []
    original = training.model.train_step
    def spy(inputs, metrics = None):
        result = original(inputs, metrics)
        calls.append((inputs[1], dict(metrics)))
        return result

    monkeypatch.setattr(training.model, 'train_step', spy)
    training.run()

    rows = [json.loads(row) for row in (path.parent / 'manifest' / 'model' / 'loss.jsonl').read_text().splitlines()]
    if targets is not None: assert [t for t, _ in calls] == targets
    assert len(rows) == 1
    assert rows[0]['train_scored_bytes'] == scored_bytes
    assert rows[0]['train_bpb'] == pytest.approx(
        sum(c['crossentropy'] for t, c in calls if t != 256) / (math.log(2) * scored_bytes), rel = 1e-12
    )

@pytest.mark.parametrize(('updates', 'interval', 'ends'), [
    (1, 2, [1]), (2, 2, [2]), (5, 2, [2, 4, 5]),
], ids=['partial', 'exact', 'multiple'])
def test_loss_report_values(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    updates: int, interval: int, ends: list[int]
):
    mock_workspace.write('train.bin', b'abcdef')
    mock_workspace.write('held.bin', b'WXYZ')
    run = runtime.TrainingRun(
        mock_workspace.get(mock_workspace.checkpoint), str(mock_workspace.get('train.bin')), str(mock_workspace.get('held.bin')),
        helpers.MockConfig().config, None, 11, updates,
        configs.Intervals(interval, 100, 100, 100), SAMPLING._replace(length = 1), max_bytes = 4
    )
    losses, components = [], []
    original = run.model.train_step
    def capture(inputs, metrics=None):
        result = original(inputs, metrics)
        losses.append(float(result[0].item()))
        components.append(dict(metrics))
        return result
    monkeypatch.setattr(run.model, 'train_step', capture)
    ticks = iter(range(2, 2 * len(ends) + 1, 2))
    monkeypatch.setattr(runtime, 'time', SimpleNamespace(perf_counter=lambda: next(ticks)))
    run.start = run.last_report = 0
    run.run()
    records = [json.loads(line) for line in (run.manifest_dir / 'loss.jsonl').read_text().splitlines()]
    assert [r['completed'] for r in records] == ends
    previous = 0
    for number, row in enumerate(records, 1):
        end = row['completed']; count = end - previous
        assert row['opt_step'] == end and row['interval'] == count
        assert row['loss'] == pytest.approx(losses[end - 1])
        assert row['loss_mean'] == pytest.approx(sum(losses[previous:end]) / count)
        assert set(row['loss_components']) == set(components[0])
        for name, value in row['loss_components'].items():
            assert value == pytest.approx(sum(c[name] for c in components[previous:end]) / count)
        assert row['elapsed'] == number * 2
        assert row['updates_per_sec'] == count / 2
        previous = end

def test_train_progress(make_run: MakeRun):
    def steps(events: list[progress.Progress]) -> list[tuple[str | None, int, int]]:
        # each scored target repeats the phase
        rows = [(event.phase, event.count.done, event.opt_step) for event in events if event.count]
        return [row for index, row in enumerate(rows) if index == 0 or row != rows[index - 1]]

    events = []
    make_run(updates = 3, intervals = (2, 2, 2, 2), callback = events.append).run()

    assert events[0] == progress.Progress('loading')
    assert steps(events) == [
        (None, 0, 0), (None, 1, 1),
        ('evaluating', 2, 2), ('sampling', 2, 2), ('saving', 2, 2), (None, 2, 2),
        (None, 3, 3), ('evaluating', 3, 3), ('saving', 3, 3)
    ]

    assert all(event.count.total == 3 for event in events if event.count)
    assert [event.part.done for event in events if event.part] == [1, 2, 3] * 2
    assert [event.loss is None for event in events if event.count][:2] == [True, False]

    # a resumed run counts its own steps, apart from the optimizer's
    events.clear()
    make_run(updates = 1, resume = True, callback = events.append).run()
    assert steps(events) == [(None, 0, 3), (None, 1, 4), ('evaluating', 1, 4), ('saving', 1, 4)]

def test_progress_keeps_training_identical(
    make_run: MakeRun, model_snapshot: helpers.SnapshotModel, assert_snapshots_match: helpers.AssertSnapshots
):
    events = []
    watched = make_run(updates = 4, intervals = (1, 2, 2, 2), callback = events.append)
    watched.run()
    assert events

    # the same steps with nothing reported, scored or sampled in between
    plain = runtime.check.build(helpers.MockConfig().config, None, 11)
    plain.reset()
    for current, target in zip(b'abcd', b'bcde'): plain.train_step(runtime.model.ModelInputs(current, target, False))

    assert_snapshots_match(model_snapshot(watched.model), model_snapshot(plain))
    assert rows(watched.manifest_dir / 'eval.jsonl')[-1]['full'] == pytest.approx(runtime.benchmark.bpb_score(plain, [b'WXYZ'])['full'])
    assert watched.sample_dir.joinpath('step_000000000004.bin').read_bytes() == runtime.sample(
        plain, SAMPLING.prompt, SAMPLING.length, SAMPLING.seed
    )

def test_non_finite_loss_warns_once(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    events = []
    run = make_run(updates = 3, intervals = (1, 100, 100, 100), callback = events.append)
    original = run.model.train_step

    def diverge(inputs, metrics = None):
        _, outputs = original(inputs, metrics)
        return mx.array(math.nan), outputs

    monkeypatch.setattr(run.model, 'train_step', diverge)
    run.run()

    warnings = [event.warning for event in events if event.warning]
    assert warnings == ['Training loss became nan at opt step 1, the run continues']
    assert manifest(run)['run']['status'] == 'complete'
    assert [row['loss'] for row in rows(run.manifest_dir / 'loss.jsonl')] == [None] * 3

def test_non_finite_eval_score_warns(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': math.nan}})
    events = []
    make_run(updates = 2, intervals = (100, 100, 1, 100), callback = events.append).run()

    assert [event.warning for event in events if event.warning] == ['Eval bpb became nan at opt step 1, the run continues']

def test_library_runs_record_no_command_line(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, 'argv', ['mine.py', '--api-token', 'abc'])
    run = make_run()
    run.run()

    assert manifest(run)['environment']['command'] is None

def test_keep_best_across_resume(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    scores = iter([5.0, 3.0, math.nan, 4.0, 3.5, 2.0])
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': next(scores)}})

    def train(**options) -> runtime.TrainingRun:
        run = make_run(intervals = (10, 100, 1, 100), keep_best = True, **options)
        run.run()
        return run

    first = train(updates = 4)
    assert (first.best['bpb'], first.best['opt_step']) == (3.0, 2)
    assert checkpoint.load(first.best_path).model.optimizer.opt.state['step'].item() == 2
    assert first.opt_step == 4

    # a resume does not replace the kept model with a worse one
    resumed = train(updates = 1, resume = True)
    assert (resumed.best['bpb'], resumed.best['opt_step']) == (3.0, 2)
    assert train(updates = 1, resume = True).best['opt_step'] == 6

@pytest.fixture
def keep_best(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch) -> Callable[..., runtime.TrainingRun]:
    def train(score: float, **options: Any) -> runtime.TrainingRun:
        monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': score}})
        run = make_run(updates = 1, intervals = (10, 100, 100, 100), **{'keep_best': True, **options})
        run.run()
        return run

    return train

def test_keep_best_never_keeps_a_diverged_score(keep_best: Callable[..., runtime.TrainingRun]):
    run = keep_best(math.nan)
    assert run.best is None and not run.best_path.exists() and not (run.manifest_dir / 'best.json').exists()

    assert keep_best(3.0, resume = True).best['bpb'] == 3.0

def test_keep_best_follows_moved_eval_data(mock_workspace: helpers.MockWorkspace, keep_best: Callable[..., runtime.TrainingRun]):
    keep_best(3.0)
    mock_workspace.write('moved.bin', mock_workspace.read('held.bin', binary = True))

    assert keep_best(4.0, resume = True, held = 'moved.bin').best['bpb'] == 3.0

@pytest.mark.parametrize(('held', 'options'), [
    (b'QRST', {}), (b'WXYZ', {'max_bytes': 3}),
], ids = ['rewritten', 'budget'])
def test_keep_best_starts_over_on_other_eval_data(
    mock_workspace: helpers.MockWorkspace, keep_best: Callable[..., runtime.TrainingRun],
    held: bytes, options: dict[str, Any]
):
    keep_best(3.0)
    mock_workspace.write('held.bin', held)

    events = []
    resumed = keep_best(4.0, resume = True, callback = events.append, **options)

    assert resumed.best['bpb'] == 4.0
    assert len([event.warning for event in events if event.warning]) == 1

def test_keep_best_replaces_a_missing_file(keep_best: Callable[..., runtime.TrainingRun]):
    keep_best(3.0).best_path.unlink()
    resumed = keep_best(4.0, resume = True)

    assert resumed.best['bpb'] == 4.0 and resumed.best_path.is_file()

@pytest.mark.parametrize('case', ['no-record', 'old-record', 'other-file', 'fresh-start', 'restarted'])
def test_keep_best_never_replaces_another_best(
    keep_best: Callable[..., runtime.TrainingRun], monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    case: str
):
    first = keep_best(3.0)

    match case:
        case 'no-record': (first.manifest_dir / 'best.json').unlink()
        case 'old-record':  # one that does not say which file it describes
            kept_keys = {key: value for key, value in first.best.items() if key not in ('data', 'sha256')}
            files.write_json(first.manifest_dir / 'best.json', kept_keys)
        case 'other-file': first.best_path.write_bytes(first.best_path.read_bytes() + b' ')
        case 'fresh-start': first.checkpoint.unlink()
        case 'restarted': keep_best(5.0, keep_best = False)  # a new model under the same name, without --keep-best

    kept = first.best_path.read_bytes()
    monkeypatch.setattr(runtime.model.Model, 'train_step', forbid_call)

    with pytest.raises(TMTError, match = 'is not a best this run saved'): keep_best(2.0, resume = case != 'fresh-start')
    assert first.best_path.read_bytes() == kept

def test_time_limit_counts_training_steps_only(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    clock = itertools.count()
    events = []
    run = make_run(updates = 100, intervals = (2, 100, 2, 100), time_limit = 3, callback = events.append)

    # each reading of the clock moves it on a second, so a step measures one second
    monkeypatch.setattr(runtime, 'time', SimpleNamespace(perf_counter = lambda: next(clock)))
    run.run()

    assert (run.completed, run.opt_step, run.trained) == (3, 3, 3)
    assert manifest(run)['run']['status'] == 'complete'
    training = manifest(run)['training']
    segment, = training.pop('lineage')
    assert (segment['end'], segment['asked']) == (3, {'updates': 100, 'time_limit': 3})
    assert training == {'seed': 11, 'init_seed': 11, 'updates': 100, 'resume': False, 'time_limit': 3}
    assert events[-1].time_left == 0

def stretches(run: runtime.TrainingRun) -> list[tuple[int, dict[str, Any] | None]]:
    return [(segment['end'], segment.get('asked')) for segment in manifest(run)['training']['lineage']]

def test_resume_killed_before_its_first_write_keeps_the_manifest(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    make_run().run()
    run = make_run(resume = True)
    prior = manifest(run)

    # a SystemExit that nothing in run() catches stands in for a kill, which would skip the finally block too
    def killed(*args, **kwargs): raise SystemExit
    monkeypatch.setattr(run, 'write_manifest', killed)
    with pytest.raises(SystemExit): run.run()

    assert manifest(run) == prior

def test_manifest_and_logs_keep_to_the_saved_step(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    run = make_run(updates = 6, intervals = (1, 3, 1, 2))
    step = run.model.train_step

    def fail_on_sixth(*args):
        if run.completed == 5: raise RuntimeError('stopped')
        return step(*args)

    monkeypatch.setattr(run.model, 'train_step', fail_on_sixth)
    with pytest.raises(RuntimeError, match = 'stopped'): run.run()

    def steps(name: str) -> list[int]: return [row['opt_step'] for row in rows(run.manifest_dir / f'{name}.jsonl')]

    assert manifest(run)['progress'] == {'completed': 3, 'opt': {'initial': 0, 'current': 3}}
    assert [segment['end'] for segment in manifest(run)['training']['lineage']] == [3]
    assert steps('eval') == [1, 2, 3, 4, 5]

    # readers stop at the saved step
    found, = report.collect([run.checkpoint])
    saved = rows(run.manifest_dir / 'eval.jsonl')[:3]
    assert (found.step, found.history['bpb']) == (3, [row['full']['bpb'] for row in saved])
    assert found.eval.bpb == saved[-1]['full']['bpb'] and len(found.history['loss']) == 3
    assert found.sample.opt_step == 2

    # and a resume drops what came after it, so no step is logged twice
    make_run(updates = 1, resume = True, intervals = (1, 100, 1, 100)).run()
    assert (steps('loss'), steps('eval'), steps('samples')) == ([1, 2, 3, 4], [1, 2, 3, 4], [2])

def test_resume_of_an_older_checkpoint_sets_the_logs_aside_before_trimming_them(make_run: MakeRun):
    every = (1, 1, 1, 1)
    run = make_run(updates = 2, intervals = every)
    run.run()
    older = run.checkpoint.read_bytes()
    make_run(updates = 2, resume = True, intervals = every).run()

    logs = {name: (run.manifest_dir / f'{name}.jsonl').read_bytes() for name in ('loss', 'eval', 'samples')}
    assert not list(run.manifest_dir.glob('*_old_*.jsonl'))  # nothing was trimmed yet

    run.checkpoint.write_bytes(older)
    events = []
    make_run(updates = 1, resume = True, intervals = every, callback = events.append).run()

    assert {path.name.split('_old_')[0]: path.read_bytes() for path in run.manifest_dir.glob('*_old_*.jsonl')} == logs
    warning, = [event.warning for event in events if event.warning]
    assert '6 log row(s)' in warning and str(run.manifest_dir) in warning

# the kept best holds its weights whether or not the run got as far as saving that step
@pytest.mark.parametrize('save', [3, 100], ids = ['between-saves', 'before-any-save'])
@pytest.mark.parametrize('change', [None, 'data', 'file'], ids = ['kept', 'other-data', 'other-file'])
def test_best_counts_a_kept_best_newer_than_the_last_save(
    make_run: MakeRun, monkeypatch: pytest.MonkeyPatch, save: int, change: str | None
):
    scores = iter([5.0, 4.0, 3.0, 2.0, 1.0])
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': next(scores)}})
    run = make_run(updates = 6, intervals = (1, save, 1, 100), keep_best = True)
    step = run.model.train_step

    def fail_on_sixth(*args):
        if run.completed == 5: raise RuntimeError('stopped')
        return step(*args)

    monkeypatch.setattr(run.model, 'train_step', fail_on_sixth)
    with pytest.raises(RuntimeError, match = 'stopped'): run.run()

    if change == 'data': files.write_json(run.manifest_dir / 'best.json', {**run.best, 'data': 'sha256:other'})
    if change == 'file': run.best_path.write_bytes(run.best_path.read_bytes() + b' ')

    found, = report.collect([run.checkpoint.parent])  # there is no checkpoint if nothing was saved
    logged = 3.0 if save == 3 else None

    assert (found.best and found.best.bpb) == (1.0 if change is None else logged)

def test_lineage_keeps_each_resume_apart(make_run: MakeRun):
    make_run(updates = 2).run()
    run = make_run(updates = 3, resume = True)
    run.run()

    # the resume started the data again, which one run of 5 steps would not have
    assert stretches(run) == [(2, None), (5, None)]

@pytest.mark.parametrize('limit', [None, 4], ids = ['steps', 'time-limit'])
def test_lineage_of_a_kept_best_stops_at_its_step(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch, limit: int | None):
    scores = iter([5.0, 1.0, 5.0, 5.0, 5.0])
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': next(scores)}})

    # a step measures one second, so a limit of 4 stops the run after 4 steps
    monkeypatch.setattr(runtime, 'time', SimpleNamespace(perf_counter = itertools.count().__next__))
    make_run(updates = 4 if limit is None else 100, intervals = (100, 100, 1, 100), keep_best = True, time_limit = limit).run()

    run = make_run(updates = 1, resume = True, file = 'model.best')
    assert run.opt_step == 2
    run.run()
    assert stretches(run) == [(2, None), (3, None)]

def test_lineage_says_what_a_run_was_asked_only_if_it_finished(make_run: MakeRun, monkeypatch: pytest.MonkeyPatch):
    run = make_run(updates = 100, intervals = (2, 2, 100, 100), time_limit = 100)
    step = run.model.train_step

    def fail_on_third(*args):
        if run.completed == 2: raise RuntimeError('stopped')
        return step(*args)

    monkeypatch.setattr(run.model, 'train_step', fail_on_third)
    with pytest.raises(RuntimeError, match = 'stopped'): run.run()

    assert stretches(run) == [(2, None)]

@pytest.mark.parametrize(('lineage', 'seed'), [([], 11), (5, None)], ids = ['short', 'damaged'])
def test_lineage_that_cannot_reach_the_checkpoint_is_unknown(make_run: MakeRun, lineage: Any, seed: int | None):
    first = make_run()
    first.run()

    record = manifest(first)
    record['training']['lineage'] = lineage
    (first.manifest_dir / 'manifest.json').write_text(json.dumps(record))

    for _ in range(2):  # it stays unknown
        run = make_run(resume = True)
        run.run()
        assert manifest(run)['training']['lineage'] is None

    assert manifest(run)['training']['init_seed'] == seed
