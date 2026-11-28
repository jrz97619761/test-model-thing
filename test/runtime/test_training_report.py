import json, math
import pytest

from tmt.runtime.checkpoint import DEFAULT_CONFIG
from tmt.runtime.runtime import TrainingRun

def run(tmp_path, monkeypatch, docs, merges = None):
    data = tmp_path / 'train'; data.mkdir()
    for i, doc in enumerate(docs): (data / f'{i:03d}.bin').write_bytes(doc)
    held = tmp_path / 'eval'; held.mkdir(); (held / 'a.bin').write_bytes(b'ABC')
    config = {**DEFAULT_CONFIG, 'dim': 4, 'layers': 1, 'spread': 4}
    path = tmp_path / 'runs' / 'r' / 'model.safetensors'

    updates = sum(len(doc) for doc in docs) if merges is None else 3
    training = TrainingRun(
        path, str(data / '*'), str(held / '*'), config, merges, 11, updates,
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

    rows = (path.parent / 'manifest' / 'model' / 'loss.jsonl').read_text().splitlines()
    return [json.loads(row) for row in rows], calls

def test_train_bpb_byte_mode(tmp_path, monkeypatch):
    rows, calls = run(tmp_path, monkeypatch, [b'ABCD', b'EFG'])

    assert len(rows) == 1
    assert rows[0]['train_scored_bytes'] == 5
    assert rows[0]['train_bpb'] == pytest.approx(
        sum(c['crossentropy'] for t, c in calls if t != 256) / (math.log(2) * 5), rel = 1e-12
    )

def test_train_bpb_bpe_bytes(tmp_path, monkeypatch):
    rows, calls = run(tmp_path, monkeypatch, [b'ABABC'], merges = [[65, 66]])

    assert [t for t, _ in calls] == [257, 67, 256]
    assert rows[0]['train_scored_bytes'] == 3
