from __future__ import annotations
import pytest

import mlx.core as mx

import math
import random

from tmt.model.model import Model
from tmt.model.blocks import LOSSES, Loss

def test_model_recurrence(model_init):
    model: Model = model_init({'block': 'tmt0'})
    model.reset()

    layer = model.blocks[0]
    byte = mx.array(65)

    encoded = model.encoder(byte)
    decay = mx.sigmoid(layer.decay)

    expected_state = mx.array(encoded)
    (_, first_states, _), _ = model.step(byte, frozen = True)
    assert mx.allclose(first_states[0]['states'], expected_state, atol = 1e-06).item()

    expected_state = decay * expected_state + encoded
    (_, second_states, _), _ = model.step(byte, frozen = True)
    assert mx.allclose(second_states[0]['states'], expected_state, atol = 1e-06).item()

def test_model_loss(model_init):
    model: Model = model_init()
    lossfn: Loss = LOSSES[model.config['loss']](model.config, model.aux)

    x = mx.array([0.0, 0.5, 1.0, 1.5])
    output = mx.arange(257) * 0.001
    target = mx.array(67)

    mx.eval(x, output, target)

    fields = {
        'x': x, 'output': output,
        'target': target, 'target_emb': mx.stop_gradient(model.encoder(target))
    }
    model_components: dict[str, mx.array] = {}
    model_loss = model.loss.loss(fields.copy(), model_components)

    loss_components: dict[str, mx.array] = {}
    loss = lossfn.loss(fields.copy(), loss_components)

    assert model_components.keys() == loss_components.keys()

    assert float(model_loss.item()) == pytest.approx(float(loss.item()), rel = 0, abs = 1e-5)
    for name, value in loss_components.items():
        assert float(model_components[name].item()) == pytest.approx(float(value.item()), rel = 0, abs = 1e-5), name

def test_model_stop_token(model_init):
    model: Model = model_init({'loss': 'ceonly'})
    logits, stop = model.decoder(mx.zeros((model.config['dim'], )))

    assert logits.shape == (257, )
    assert float(stop.item()) == pytest.approx(float(mx.softmax(logits)[256].item()))
    assert 'stop' not in model.decoder.parameters()

    forced = mx.full((257, ), -100.0)
    forced[256] = 100.0
    assert int(model.sample(forced).item()) == 256

    x = mx.zeros((model.config['dim'], ))
    expected = float((-forced[256] + mx.logsumexp(forced)).item())

    loss = model.loss.loss({
        'x': x, 'output': forced,
        'target': mx.array(256), 'target_emb': mx.stop_gradient(model.encoder(mx.array(256)))
    }, {})
    assert float(loss.item()) == pytest.approx(expected)

def test_model_train_step(monkeypatch, model_init):
    model: Model = model_init()

    def trigger(*args, **kwargs): pytest.fail('model.sample called')
    monkeypatch.setattr(model, 'sample', trigger)

    cases = [((97, 98, False), 23), ((98, 99, True), 29)]
    for step, (inputs, seed) in enumerate(cases, start = 1):
        mx.random.seed(seed)
        expected = mx.random.uniform(shape = (1, )).item()
        mx.random.seed(seed)

        loss, (output, stop) = model.train_step(inputs)
        assert mx.random.uniform(shape = (1, )).item() == expected
        assert (output.shape, stop.shape) == ((257, ), (1, ))
        assert math.isfinite(float(loss.item()))
        assert int(model.optimizer.opt.state['step'].item()) == step

def test_optimizer_traces_once(monkeypatch, model_init):
    model: Model = model_init()
    optimizer = model.optimizer.opt

    calls = []
    original = optimizer.apply_gradients

    def counted(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(optimizer, 'apply_gradients', counted)

    model.reset()
    for i in range(20): model.train_step((65 + i, 66 + i, False))

    assert int(optimizer.state['step'].item()) == 20
    assert len(calls) <= 2

# batched training

def params_and_optimizer(model_snapshot, model, prefix = ('parameters', 'optimizer')):
    return {key: value for key, value in model_snapshot(model).items() if key.startswith(prefix)}

def assert_close(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        assert mx.allclose(mx.array(actual[key]), mx.array(expected[key]), rtol = 1e-4, atol = 5e-5).item(), key

@pytest.mark.parametrize('loss', ['tmt0', 'ceonly'])
@pytest.mark.parametrize(('rows', 'active'), [(2, [0, 1]), (3, [1])], ids = ['twin', 'idle'])
def test_batch_matches_single_stream(model_init, model_snapshot, loss, rows, active):
    doc = [65, 66, 65, 67, 66]
    single = model_init({'layers': 2, 'loss': loss})
    batched = model_init({'layers': 2, 'loss': loss})

    single.reset()
    for index, token in enumerate(doc):
        end = index == len(doc) - 1
        single.train_step((token, 256 if end else doc[index + 1], end))

    batched.batch_begin(rows)
    batched.batch_reset(list(range(rows)))
    for index, token in enumerate(doc):
        target = 256 if index == len(doc) - 1 else doc[index + 1]
        weights = [1.0 if row in active else 0.0 for row in range(rows)]
        _, nll = batched.batch_train_step(
            [token if row in active else 7 for row in range(rows)],
            [target if row in active else 9 for row in range(rows)], weights
        )
        assert len(nll) == rows
    batched.batch_end()

    # multi-row kernels round differently from the single-stream path, so compare parameters within tolerance
    assert_close(params_and_optimizer(model_snapshot, batched, 'parameters'), params_and_optimizer(model_snapshot, single, 'parameters'))

def test_batch_reset_restarts_one_stream(model_init, model_snapshot, monkeypatch):
    import mlx.core as mx
    from tmt.model.blocks import TMT0Block

    # a float32 pool makes one batched stream sum exactly like train_step
    monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', mx.float32)
    first, second = [70, 71, 70], [65, 66, 65, 67]
    single = model_init({'layers': 2})
    batched = model_init({'layers': 2})

    for doc in (first, second):
        single.reset()
        for index, token in enumerate(doc):
            end = index == len(doc) - 1
            single.train_step((token, 256 if end else doc[index + 1], end))

    batched.batch_begin(1)
    for doc in (first, second):
        batched.batch_reset([0])
        for index, token in enumerate(doc):
            target = 256 if index == len(doc) - 1 else doc[index + 1]
            batched.batch_train_step([token], [target], [1.0])

    assert params_and_optimizer(model_snapshot, batched) == params_and_optimizer(model_snapshot, single)
    batched.batch_end()
    assert not hasattr(batched.blocks[0], '_batch')

def test_batch_validation(model_init):
    from tmt.model.blocks import Block
    from tmt.util.validation import ValidationError

    model = model_init()
    with pytest.raises(ValidationError, match = 'batch_begin first'): model.batch_train_step([65], [66], [1.0])

    model.batch_begin(2)
    with pytest.raises(ValidationError, match = 'should have 2 rows'): model.batch_train_step([65], [66], [1.0])

    with pytest.raises(ValidationError, match = 'does not support batched training'): Block(model.config, model.aux).batch_begin(2)

def test_float16_pool_tracks_float32(model_init, model_snapshot, monkeypatch):
    import mlx.core as mx
    from tmt.model.blocks import TMT0Block

    docs = [[65, 66, 65, 67, 66], [70, 71, 70, 72]]
    runs = {}
    for dtype in (mx.float32, mx.float16):
        monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', dtype)
        model = model_init({'layers': 2})
        model.batch_begin(2)
        model.batch_reset([0, 1])
        for index in range(5):
            currents = [doc[index] if index < len(doc) else 0 for doc in docs]
            targets = [(doc[index + 1] if index + 1 < len(doc) else 256) if index < len(doc) else 0 for doc in docs]
            model.batch_train_step(currents, targets, [1.0 if index < len(doc) else 0.0 for doc in docs])
        assert model.blocks[0]._batch['poolrows'].dtype == dtype
        model.batch_end()
        runs[dtype] = params_and_optimizer(model_snapshot, model, 'parameters')

    assert_close(runs[mx.float16], runs[mx.float32])
