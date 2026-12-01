import json
import math
import random
import signal
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from tmt.runtime import checkpoint, runtime
from tmt.util.validation import ValidationError

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

@pytest.fixture
def make_run(tmp_path, model_settings):
    def create(*, name = 'run', data = b'abcdef', updates = 3,
               intervals = (2, 100, 100, 100), resume = False, seed = 11, max_bytes = 4):
        train = tmp_path / 'train.bin'
        held = tmp_path / 'held.bin'
        if not train.exists(): train.write_bytes(data)
        if not held.exists(): held.write_bytes(b'WXYZ')
        path = tmp_path / name / 'model.safetensors'
        return runtime.TrainingRun(
            path, str(train), str(held), None if resume else model_settings,
            None, seed, updates, intervals, ('A', 7, 2), resume, max_bytes
        )

    return create

def manifest(run):
    return json.loads((run.manifest_dir / 'manifest.json').read_text())

def train_inputs(run, monkeypatch):
    inputs_seen = []
    original = run.model.train_step

    def capture(inputs, metrics = None):
        inputs_seen.append(inputs)
        return original(inputs, metrics)

    with monkeypatch.context() as patch:
        patch.setattr(run.model, 'train_step', capture)
        run.run()

    return inputs_seen

def test_byte_pairs_resume_and_archives(make_run, monkeypatch, model_snapshot):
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

def test_save_cadence_and_manifest(make_run, tmp_path, monkeypatch, model_settings):
    run = make_run(updates = 5, intervals = (3, 2, 100, 100))
    records = []
    original_write = checkpoint.write_json
    def capture(path, value):
        if Path(path).name == 'manifest.json': records.append(value)
        return original_write(path, value)
    monkeypatch.setattr(checkpoint, 'write_json', capture)
    run.run()
    assert [(r['run']['status'], r['progress']['completed'], r['progress']['opt']['current']) for r in records] == [
        ('running', 0, 0), ('running', 2, 2), ('running', 4, 4), ('running', 5, 5), ('complete', 5, 5)]
    final = manifest(run)
    assert final == records[-1]
    assert final['model'] == checkpoint.group_config(model_settings)
    assert final['intervals'] == {'log': 3, 'save': 2, 'eval': 100, 'sample': 100}
    assert final['sampling'] == {'prompt': 'A', 'seed': 7, 'length': 2}
    assert final['training'] == {'seed': 11, 'updates': 5, 'batch': 1, 'resume': False}
    assert final['data']['train']['files'] == [str((tmp_path / 'train.bin').resolve())]
    assert final['data']['eval']['files'] == [str((tmp_path / 'held.bin').resolve())]
    assert final['data']['eval']['max_bytes'] == 4
    assert datetime.fromisoformat(final['run']['start']).utcoffset() is not None
    assert final['run']['checkpoint'] == str(run.checkpoint.resolve())
    assert final['run']['error'] is None and run.checkpoint.is_file()

def test_resume_order_uses_local_seed(make_run, tmp_path):
    run = make_run(updates = 1)
    run.run()
    data = tmp_path / 'files'; data.mkdir()
    for i in range(8): (data / f'{i}.bin').write_bytes(b'ab')
    expected = sorted(str(p) for p in data.iterdir())
    random.Random(19).shuffle(expected)
    state = random.getstate()
    try:
        for unrelated in (7, 37):
            random.seed(unrelated)
            before = random.getstate()
            resumed = runtime.TrainingRun(run.checkpoint, str(data / '*'), str(tmp_path / 'held.bin'),
                                          None, None, 19, 1, (2, 2, 2, 2), ('A', 7, 2), True, 4)
            assert resumed.files.paths == expected
            assert resumed.files.filenames() == [str(Path(p).resolve()) for p in expected]
            assert random.getstate() == before
    finally:
        random.setstate(state)

def test_worker_thread_does_not_register_signals(make_run, monkeypatch):
    run = make_run(updates = 1)
    def forbidden(*args): pytest.fail('worker registered signal handler')
    monkeypatch.setattr(signal, 'signal', forbidden)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run.run).result(timeout=30)
    assert run.opt_step == 1

@pytest.mark.parametrize(('error', 'resume'), [(OSError, False), (KeyboardInterrupt, True)], ids=['failure', 'interrupt'])
def test_failed_run_finalizes_progress(make_run, monkeypatch, error, resume):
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
    assert record['progress'] == {'completed': 1, 'opt': {'initial': 2 if resume else 0, 'current': 3 if resume else 1}}
    row = rows(run.manifest_dir / 'loss.jsonl')[-1]
    assert (row['completed'], row['opt_step'], row['interval']) == (1, 3 if resume else 1, 1)
    if resume: assert run.checkpoint.read_bytes() == saved
    else: assert not run.checkpoint.exists()

def test_empty_and_one_byte_documents(make_run, tmp_path, monkeypatch):
    empty = make_run(data = b'', updates = 1)
    with pytest.raises(ValidationError, match='failed to locate valid training targets'): empty.run()
    assert manifest(empty)['run']['status'] == 'failed'
    assert manifest(empty)['progress']['completed'] == 0
    assert not empty.checkpoint.exists()
    (tmp_path / 'train.bin').write_bytes(b'x')
    single = make_run(name = 'single', updates = 1)
    assert train_inputs(single, monkeypatch) == [(120, 256, True)]
    assert single.opt_step == 1

def test_actions_follow_each_update(make_run, monkeypatch):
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

def test_sampling_and_evaluation_schedule_preserve_training(make_run, model_snapshot):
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

@pytest.mark.parametrize(('seed', 'updates', 'intervals', 'sampling'), [
    (-1, 1, (1, 1, 1, 1), ('A', 7, 1)),
    (2**64, 1, (1, 1, 1, 1), ('A', 7, 1)),
    (11, 1, (1, 1, 1, 1), ('A', -1, 1)),
    (11, 1, (1, 1, 1, 1), ('', 7, 1)),
    (11, 0, (1, 1, 1, 1), ('A', 7, 1)),
    (11, 1, (1, 1, 1, 1), ('A', 7, 0)),
    *[(11, 1, tuple(0 if i == j else 1 for i in range(4)), ('A', 7, 1)) for j in range(4)],
], ids=['seed-low', 'seed-high', 'sample-seed', 'prompt', 'updates', 'length', 'log', 'save', 'eval', 'sample'])
def test_training_validation_before_file_work(tmp_path, monkeypatch, forbid_call, seed, updates, intervals, sampling):
    monkeypatch.setattr(checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(ValidationError):
        runtime.TrainingRun(tmp_path / 'model.safetensors', 'missing', 'missing', None, None,
                            seed, updates, intervals, sampling)
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize('resume', [False, True], ids = ['fresh', 'resume'])
@pytest.mark.parametrize('phase', ['update', 'sample', 'eval', 'save'])
def test_interrupt_saves_completed_update(tmp_path, monkeypatch, model_init, model_settings, model_snapshot, assert_snapshots_match, resume, phase):
    train = tmp_path / 'train.bin'
    held = tmp_path / 'eval.bin'
    train.write_bytes(b'ABC')
    held.write_bytes(b'ABC')
    saved = tmp_path / 'model.safetensors'
    expected = model_init()
    if resume:
        expected.train_step((65, 66, False))
        checkpoint.save(saved, expected, expected.config, None)
        expected.reset()
    expected.train_step((65, 66, False))

    intervals = (5, 1 if phase == 'save' else 5, 1 if phase == 'eval' else 5, 1 if phase == 'sample' else 5)
    training = runtime.TrainingRun(
        saved, str(train), str(held), None if resume else model_settings, None, 11, 3,
        intervals, ('A', 11, 1), resume = resume, max_bytes = 8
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
    assert all(signal.getsignal(sig) is handler for sig, handler in handlers.items())

    manifest = json.loads((tmp_path / 'manifest/model/manifest.json').read_text())
    assert manifest['run']['status'] == 'interrupted'
    step = 2 if resume else 1
    assert manifest['progress'] == {'completed': 1, 'opt': {'initial': step - 1, 'current': step}}
    losses = [json.loads(line) for line in (tmp_path / 'manifest/model/loss.jsonl').read_text().splitlines()]
    assert [row['opt_step'] for row in losses] == [step]
    loaded, _ = checkpoint.load(saved)
    assert_snapshots_match(model_snapshot(loaded), model_snapshot(expected))

@pytest.mark.parametrize(('docs', 'merges', 'updates', 'scored_bytes', 'targets'), [
    ([b'ABCD', b'EFG'], None, 7, 5, None),
    ([b'ABABC'], [[65, 66]], 3, 3, [257, 67, 256]),
], ids = ['byte', 'bpe'])
def test_train_bpb(tmp_path, monkeypatch, model_settings, docs, merges, updates, scored_bytes, targets):
    data = tmp_path / 'train'; data.mkdir()
    for i, doc in enumerate(docs): (data / f'{i:03d}.bin').write_bytes(doc)
    held = tmp_path / 'eval'; held.mkdir(); (held / 'a.bin').write_bytes(b'ABC')
    path = tmp_path / 'runs' / 'r' / 'model.safetensors'

    training = runtime.TrainingRun(
        path, str(data / '*'), str(held / '*'), model_settings, merges, 11, updates,
        (updates, 10_000, 10_000, 10_000), ('A', 1, 4), max_bytes = 64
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
def test_loss_report_values(tmp_path, monkeypatch, model_settings, updates, interval, ends):
    data = tmp_path / 'train.bin'; data.write_bytes(b'abcdef')
    held = tmp_path / 'held.bin'; held.write_bytes(b'WXYZ')
    run = runtime.TrainingRun(tmp_path / 'model.safetensors', str(data), str(held), model_settings, None,
                      11, updates, (interval, 100, 100, 100), ('A', 7, 1), max_bytes=4)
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

def test_batched_pass_interleaves_documents(tmp_path, monkeypatch, model_settings):
    data = tmp_path / 'train'; data.mkdir()
    for name, doc in (('a.bin', b'ABCD'), ('b.bin', b'EF'), ('c.bin', b'G')):
        (data / name).write_bytes(doc)
    held = tmp_path / 'held.bin'; held.write_bytes(b'WXYZ')
    path = tmp_path / 'runs' / 'r' / 'model.safetensors'

    training = runtime.TrainingRun(
        path, str(data / '*'), str(held), model_settings, None, 11, 4,
        (4, 10_000, 10_000, 10_000), ('A', 1, 4), max_bytes = 4, batch = 2
    )
    docs = [Path(name).read_bytes() for name in training.files.paths]

    calls, resets = [], []
    original_step, original_reset = training.model.batch_train_step, training.model.batch_reset
    def step(currents, targets, weights, metrics = None):
        result = original_step(currents, targets, weights, metrics)
        calls.append((currents, targets, weights, result[1]))
        return result
    def reset(rows):
        resets.append(list(rows))
        original_reset(rows)
    monkeypatch.setattr(training.model, 'batch_train_step', step)
    monkeypatch.setattr(training.model, 'batch_reset', reset)
    training.run()

    streams = [[] for _ in range(2)]
    for currents, targets, weights, _ in calls:
        for row in range(2):
            if weights[row]: streams[row].append((currents[row], targets[row]))
    pairs = lambda doc: [(doc[i], doc[i + 1] if i + 1 < len(doc) else 256) for i in range(len(doc))]
    assert sorted(streams) == sorted([pairs(docs[0]), pairs(docs[1]) + pairs(docs[2])]) or \
        sorted(streams) == sorted([pairs(docs[0]) + pairs(docs[2]), pairs(docs[1])])
    assert resets[0] == [0, 1] and sum(map(len, resets)) == 3
    assert len(calls) == 4 and calls[-1][2] == [1.0, 0.0]

    scored = [(t, n) for currents, targets, weights, nll in calls for t, w, n in zip(targets, weights, nll) if w and t != 256]
    row, = rows(path.parent / 'manifest' / 'model' / 'loss.jsonl')
    assert row['train_scored_bytes'] == len(scored) == 4
    assert row['train_bpb'] == pytest.approx(sum(n for _, n in scored) / (math.log(2) * 4), rel = 1e-6)
    assert manifest(training)['training'] == {'seed': 11, 'updates': 4, 'batch': 2, 'resume': False}

    loaded, _ = checkpoint.load(path)
    assert int(loaded.optimizer.opt.state['step'].item()) == 4
