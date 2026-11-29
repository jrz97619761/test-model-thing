import json, math
import pytest

from tmt.runtime.runtime import TrainingRun

@pytest.mark.parametrize(('docs', 'merges', 'updates', 'scored_bytes', 'targets'), [
    ([b'ABCD', b'EFG'], None, 7, 5, None),
    ([b'ABABC'], [[65, 66]], 3, 3, [257, 67, 256]),
], ids = ['byte', 'bpe'])
def test_train_bpb(tmp_path, monkeypatch, model_settings, docs, merges, updates, scored_bytes, targets):
    data = tmp_path / 'train'; data.mkdir()
    for i, doc in enumerate(docs): (data / f'{i:03d}.bin').write_bytes(doc)
    held = tmp_path / 'eval'; held.mkdir(); (held / 'a.bin').write_bytes(b'ABC')
    path = tmp_path / 'runs' / 'r' / 'model.safetensors'

    training = TrainingRun(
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
    from types import SimpleNamespace
    from tmt.runtime import runtime

    data = tmp_path / 'train.bin'; data.write_bytes(b'abcdef')
    held = tmp_path / 'held.bin'; held.write_bytes(b'WXYZ')
    run = TrainingRun(tmp_path / 'model.safetensors', str(data), str(held), model_settings, None,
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
