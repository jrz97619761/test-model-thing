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
