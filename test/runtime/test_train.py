import json
import random
import signal
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest

from tmt.runtime import checkpoint, runtime
from tmt.util.validation import ValidationError


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_run(tmp_path, model_settings, *, name='run', data=b'abcdef', updates=3,
             intervals=(2, 100, 100, 100), resume=False, seed=11, max_bytes=4):
    train = tmp_path / 'train.bin'
    held = tmp_path / 'held.bin'
    if not train.exists(): train.write_bytes(data)
    if not held.exists(): held.write_bytes(b'WXYZ')
    path = tmp_path / name / 'model.safetensors'
    return runtime.TrainingRun(path, str(train), str(held), None if resume else model_settings,
                               None, seed, updates, intervals, ('A', 7, 2), resume, max_bytes)


def manifest(run):
    return json.loads((run.manifest_dir / 'manifest.json').read_text())


def test_byte_pairs_resume_and_archives(tmp_path, monkeypatch, model_settings, model_snapshot):
    first = make_run(tmp_path, model_settings, data=bytes((0, 255, 65, 10)), updates=4)
    seen = []
    original = first.model.train_step
    def capture(inputs, metrics=None):
        seen.append(inputs)
        return original(inputs, metrics)
    monkeypatch.setattr(first.model, 'train_step', capture)
    first.run()
    assert seen == [(0, 255, False), (255, 65, False), (65, 10, False), (10, 256, True)]
    prior = manifest(first)
    prior_rows = rows(first.manifest_dir / 'loss.jsonl')
    reference = make_run(tmp_path, model_settings, name='reference', updates=4)
    reference.run()
    assert model_snapshot(first.model) == model_snapshot(reference.model)

    resumed = make_run(tmp_path, model_settings, updates=2, resume=True)
    seen_resume = []
    original_resume = resumed.model.train_step
    def capture_resume(inputs, metrics=None):
        seen_resume.append(inputs)
        return original_resume(inputs, metrics)
    monkeypatch.setattr(resumed.model, 'train_step', capture_resume)
    resumed.run()
    assert seen_resume == seen[:2]
    assert [json.loads(p.read_text()) for p in resumed.manifest_dir.glob('manifest_old_*.json')] == [prior]
    assert rows(resumed.manifest_dir / 'loss.jsonl')[:len(prior_rows)] == prior_rows
    assert manifest(resumed)['progress'] == {'completed': 2, 'opt': {'initial': 4, 'current': 6}}


def test_save_cadence_and_manifest(tmp_path, monkeypatch, model_settings):
    run = make_run(tmp_path, model_settings, updates=5, intervals=(3, 2, 100, 100))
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
    assert final['training'] == {'seed': 11, 'updates': 5, 'resume': False}
    assert final['data']['train']['files'] == [str((tmp_path / 'train.bin').resolve())]
    assert final['data']['eval']['files'] == [str((tmp_path / 'held.bin').resolve())]
    assert final['data']['eval']['max_bytes'] == 4
    assert datetime.fromisoformat(final['run']['start']).utcoffset() is not None
    assert final['run']['checkpoint'] == str(run.checkpoint.resolve())
    assert final['run']['error'] is None and run.checkpoint.is_file()


def test_resume_order_uses_local_seed(tmp_path, model_settings):
    run = make_run(tmp_path, model_settings, updates=1)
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


def test_worker_thread_does_not_register_signals(tmp_path, monkeypatch, model_settings):
    run = make_run(tmp_path, model_settings, updates=1)
    def forbidden(*args): pytest.fail('worker registered signal handler')
    monkeypatch.setattr(signal, 'signal', forbidden)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run.run).result(timeout=30)
    assert run.opt_step == 1


@pytest.mark.parametrize(('error', 'resume'), [(OSError, False), (KeyboardInterrupt, True)], ids=['failure', 'interrupt'])
def test_failed_run_finalizes_progress(tmp_path, monkeypatch, model_settings, error, resume):
    if resume:
        initial = make_run(tmp_path, model_settings, updates=2)
        initial.run()
        saved = initial.checkpoint.read_bytes()
    run = make_run(tmp_path, model_settings, updates=3, resume=resume)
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


def test_empty_and_one_byte_documents(tmp_path, monkeypatch, model_settings):
    empty = make_run(tmp_path, model_settings, data=b'', updates=1)
    with pytest.raises(ValidationError, match='failed to locate valid training targets'): empty.run()
    assert manifest(empty)['run']['status'] == 'failed'
    assert manifest(empty)['progress']['completed'] == 0
    assert not empty.checkpoint.exists()
    (tmp_path / 'train.bin').write_bytes(b'x')
    single = make_run(tmp_path, model_settings, name='single', updates=1)
    calls = []
    original = single.model.train_step
    def capture(inputs, metrics=None):
        calls.append(inputs)
        return original(inputs, metrics)
    monkeypatch.setattr(single.model, 'train_step', capture)
    single.run()
    assert calls == [(120, 256, True)]
    assert single.opt_step == 1


def test_actions_follow_each_update(tmp_path, monkeypatch, model_settings):
    run = make_run(tmp_path, model_settings, updates=2, intervals=(1, 1, 1, 1))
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


def test_sampling_and_evaluation_schedule_preserve_training(tmp_path, model_settings, model_snapshot):
    monitored = make_run(tmp_path, model_settings, updates=3, intervals=(10, 100, 2, 2))
    plain = make_run(tmp_path, model_settings, name='plain', updates=3, intervals=(10, 100, 100, 100))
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
    resumed = make_run(tmp_path, model_settings, updates=1, intervals=(10, 100, 1, 1), resume=True)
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
