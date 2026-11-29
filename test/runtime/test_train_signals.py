import json
import signal

import pytest

from tmt.runtime import checkpoint
from tmt.runtime.runtime import TrainingRun


@pytest.mark.parametrize('resume', [False, True], ids = ['fresh', 'resume'])
@pytest.mark.parametrize('phase', ['update', 'sample', 'eval', 'save'])
def test_interrupt_saves_completed_update(tmp_path, monkeypatch, model_init, model_settings, model_snapshot, resume, phase):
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
    training = TrainingRun(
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
    assert model_snapshot(loaded) == model_snapshot(expected)
