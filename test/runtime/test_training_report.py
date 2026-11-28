import json, math
import pytest

from tmt.model.blocks import LOSSES, CEOnlyLoss
from tmt.runtime.checkpoint import DEFAULT_CONFIG
from tmt.runtime.runtime import TrainingRun

def run(tmp_path, docs, updates, log_interval, merges = None, monkeypatch = None, spy = None, config_overrides = {}):
    data = tmp_path / 'train'; data.mkdir()
    for i, doc in enumerate(docs): (data / f'{i:03d}.bin').write_bytes(doc)
    held = tmp_path / 'eval'; held.mkdir(); (held / 'a.bin').write_bytes(b'ABC')
    config = {**DEFAULT_CONFIG, 'dim': 4, 'layers': 1, 'spread': 4, **config_overrides}
    path = tmp_path / 'runs' / 'r' / 'model.safetensors'
    training = TrainingRun(
        path, str(data / '*'), str(held / '*'), config, merges, 11, updates,
        (log_interval, 10_000, 10_000, 10_000), ('A', 1, 4), max_bytes = 64
    )
    if spy is not None: monkeypatch.setattr(training.model, 'train_step', spy(training.model.train_step))
    training.run()
    rows = (path.parent / 'manifest' / 'model' / 'loss.jsonl').read_text().splitlines()
    return [json.loads(row) for row in rows]

def recorder(calls):
    def wrap(original):
        def spy(inputs, metrics = None):
            result = original(inputs, metrics)
            calls.append((inputs[1], dict(metrics)))
            return result
        return spy
    return wrap

def test_train_bpb_byte_mode(tmp_path, monkeypatch):
    calls = []
    rows = run(tmp_path, [b'ABCD', b'EFG'], 7, 7, monkeypatch = monkeypatch, spy = recorder(calls))

    assert len(calls) == 7
    assert sum(1 for t, _ in calls if t == 256) == 2

    assert len(rows) == 1
    assert rows[0]['train_scored_bytes'] == 5
    assert rows[0]['train_bpb'] == pytest.approx(
        sum(c['crossentropy'] for t, c in calls if t != 256) / (math.log(2) * 5), rel = 1e-12
    )

def test_train_bpb_excludes_stop_only_interval(tmp_path):
    rows = run(tmp_path, [b'A', b'B'], 2, 2)

    assert len(rows) == 1
    assert rows[0]['train_bpb'] is None
    assert rows[0]['train_scored_bytes'] == 0

def test_train_bpb_bpe_bytes(tmp_path, monkeypatch):
    calls = []
    rows = run(tmp_path, [b'ABABC'], 3, 3, merges = [[65, 66]], monkeypatch = monkeypatch, spy = recorder(calls))

    assert [t for t, _ in calls] == [257, 67, 256]
    assert len(rows) == 1
    assert rows[0]['train_scored_bytes'] == 3

def test_train_bpb_none_without_nll(tmp_path, monkeypatch):
    class Plain(CEOnlyLoss): nll = None
    monkeypatch.setitem(LOSSES, 'plain', Plain)

    rows = run(tmp_path, [b'ABCD', b'EFG'], 7, 3, config_overrides = {'loss': 'plain'})

    assert rows
    for row in rows:
        assert row['train_bpb'] is None
        assert row['train_scored_bytes'] == 0

def test_loss_row_field_order(tmp_path):
    rows = run(tmp_path, [b'ABCD', b'EFG'], 7, 7)

    assert list(rows[0]) == [
        'completed', 'opt_step', 'loss', 'loss_mean', 'loss_components',
        'train_bpb', 'train_scored_bytes', 'interval', 'elapsed', 'updates_per_sec'
    ]
