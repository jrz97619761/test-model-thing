from __future__ import annotations
import pytest

import mlx.core as mx

import math
import random

from tmt.model.model import Model
from tmt.model.blocks import LOSSES, Loss, TMT0Block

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

def test_model_tied_head(model_init):
    untied, tied = model_init(), model_init({'tie': True})
    vocab, dim = tied.encoder.embed.weight.shape
    assert untied.count() - tied.count() == vocab * dim

    assert set(tied.decoder.parameters()) == {'bias'}
    assert tied.decoder.tied and not untied.decoder.tied

    x = mx.arange(dim, dtype = mx.float32) * 0.1
    logits, stop = tied.decoder(x)
    assert mx.allclose(logits, tied.encoder.embed.weight @ x + tied.decoder.bias, atol = 1e-5).item()
    assert mx.allclose(stop, mx.softmax(logits)[256:257]).item()

    # one table: an update to the encoder changes the logits
    tied.encoder.embed.weight = tied.encoder.embed.weight * 2.0
    assert mx.allclose(tied.decoder.logits(x), 2.0 * logits - tied.decoder.bias, atol = 1e-5).item()

def test_model_tie_validation(model_init):
    from tmt.util.validation import ValidationError
    with pytest.raises(ValidationError, match = 'tie'): model_init({'tie': 1})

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

def test_optimizer_traces_once(spy, model_init):
    model: Model = model_init()
    calls = spy(model.optimizer.opt, 'apply_gradients')

    model.reset()
    for i in range(20): model.train_step((65 + i, 66 + i, False))

    assert int(model.optimizer.opt.state['step'].item()) == 20
    assert len(calls) <= 2

# batched training

def pairs(doc):
    return list(zip(doc, [*doc[1:], 256]))

def train_single(model, docs):
    for doc in docs:
        model.reset()
        for token, target in pairs(doc): model.train_step((token, target, target == 256))

def train_batched(model, streams, weights):
    # row r trains streams[r] and resets when it starts a document; every row stops with the shortest stream
    rows = [[(index == 0, *pair) for doc in docs for index, pair in enumerate(pairs(doc))] for docs in streams]
    for step in zip(*rows):
        model.batch_reset([row for row, (start, _, _) in enumerate(step) if start])
        model.batch_train_step([token for _, token, _ in step], [target for _, _, target in step], weights)

def params_and_optimizer(model_snapshot, model, prefix = ('parameters', 'optimizer')):
    return {key: value for key, value in model_snapshot(model).items() if key.startswith(prefix)}

def assert_close(batched, single, model_snapshot):
    # multi-row kernels round differently from the single-stream path, so compare parameters within tolerance
    actual, expected = (params_and_optimizer(model_snapshot, model, 'parameters') for model in (batched, single))
    assert actual.keys() == expected.keys()
    for key in expected:
        assert mx.allclose(mx.array(actual[key]), mx.array(expected[key]), rtol = 1e-4, atol = 5e-5).item(), key

@pytest.mark.parametrize('tie', [False, True], ids = ['untied', 'tied'])
@pytest.mark.parametrize('loss', ['tmt0', 'ceonly'])
@pytest.mark.parametrize('weights', [[1.0, 1.0], [0.0, 1.0, 0.0]], ids = ['twin', 'idle'])
def test_batch_matches_single_stream(model_init, model_snapshot, tie, loss, weights):
    doc = [65, 66, 65, 67, 66]
    single, batched = (model_init({'layers': 2, 'loss': loss, 'tie': tie}) for _ in range(2))
    train_single(single, [doc])

    batched.batch_begin(len(weights))
    train_batched(batched, [[doc if weight else [7] * len(doc)] for weight in weights], weights)
    assert_close(batched, single, model_snapshot)

def test_batch_reset_restarts_one_stream(model_init, model_snapshot, monkeypatch):
    # a float32 pool makes one batched stream sum exactly like train_step
    monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', mx.float32)
    docs = [[70, 71, 70], [65, 66, 65, 67]]
    single, batched = model_init({'layers': 2}), model_init({'layers': 2})
    train_single(single, docs)

    batched.batch_begin(1)
    train_batched(batched, [docs], [1.0])
    assert params_and_optimizer(model_snapshot, batched) == params_and_optimizer(model_snapshot, single)

    batched.batch_end()
    assert not any(hasattr(batched.blocks[0], name) for name in ('_inputs', '_batch', '_pool'))

def test_batch_validation(model_init):
    from tmt.model.blocks import Block
    from tmt.util.validation import ValidationError

    model = model_init()
    with pytest.raises(ValidationError, match = 'batch_begin first'): model.batch_train_step([65], [66], [1.0])

    model.batch_begin(2)
    with pytest.raises(ValidationError, match = 'should have 2 rows'): model.batch_train_step([65], [66], [1.0])

    with pytest.raises(ValidationError, match = 'does not support batched training'): Block(model.config, model.aux).batch_begin(2)

def test_float16_pool_tracks_float32(model_init, model_snapshot, monkeypatch):
    models = {}
    for dtype in (mx.float32, mx.float16):
        monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', dtype)
        models[dtype] = model_init({'layers': 2})
        models[dtype].batch_begin(2)
        train_batched(models[dtype], [[[65, 66, 65, 67, 66]], [[70, 71, 70, 72, 70]]], [1.0, 1.0])
        assert models[dtype].blocks[0]._batch['poolrows'].dtype == dtype

    assert_close(models[mx.float16], models[mx.float32], model_snapshot)

def test_batch_step_evaluates_once(model_init, spy):
    model = model_init({'layers': 2})
    model.batch_begin(2)
    calls = spy(mx, 'eval')

    # the first step builds the compiled optimizer; the reset stays lazy until the next update
    for step in range(1, 5):
        if step == 3: model.batch_reset([1])
        model.batch_train_step([64 + step, 70 + step], [65 + step, 71 + step], [1.0, 1.0])
        assert len(calls) == step

def test_batch_reuses_slots_across_streams(model_init, model_snapshot, monkeypatch):
    monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', mx.float32)
    docs = [[65, 66, 65, 67], [70, 71, 70, 72, 66]]
    single, batched = model_init({'layers': 2}), model_init({'layers': 2})
    train_single(single, docs)

    # row 1 has weight 0 and resets on different steps from row 0, so each row reuses slots the other freed
    batched.batch_begin(2)
    train_batched(batched, [docs, [[80, 81, 82], [65, 90], [91, 92, 93, 91]]], [1.0, 0.0])
    assert_close(batched, single, model_snapshot)

    # 512 allocations, far more than one chunk, so the pool only stays bounded through reuse
    train_batched(batched, [[[2 * i, 2 * i + 1] for i in range(128)], [[2 * i + 1, 2 * i] for i in range(128)]], [1.0, 1.0])
    assert batched.blocks[0]._batch['poolrows'].shape[0] == TMT0Block.POOL_CHUNK

def test_compiled_batch_matches_uncompiled(model_init, model_snapshot, spy, monkeypatch):
    compiled, reference = model_init({'layers': 2}), model_init({'layers': 2})
    for block in reference.blocks: monkeypatch.setattr(block, 'batch_inputs', lambda: None)
    traced = spy(compiled.blocks[0], 'batch_call')

    def train(model):
        results, fields = [], []
        for size, streams in ((3, [[[65, 66, 65, 67, 66, 68]], [[70, 71], [72, 70, 73, 74]], [[80, 81, 80], [82, 83, 84]]]), (2, [[[90, 91, 92]], [[93, 90, 94]]])):
            model.batch_begin(size)
            rows = [[(index == 0, *pair) for doc in docs for index, pair in enumerate(pairs(doc))] for docs in streams]
            for step in zip(*rows):
                model.batch_reset([row for row, (start, _, _) in enumerate(step) if start])
                results.append(model.batch_train_step([token for _, token, _ in step], [target for _, _, target in step], [1.0] * size))
            fields += [field.tolist() for block in model.blocks for field in block.batch_fields()]
            model.batch_end()
        return results, fields

    # rows 1 and 2 restart mid-pass, and the second pass compiles again for its new batch size
    (compiled_results, compiled_fields), (reference_results, reference_fields) = train(compiled), train(reference)
    assert len(traced) == 2 and len(compiled_results) == 9
    for (loss, nll), (expected_loss, expected_nll) in zip(compiled_results, reference_results):
        assert loss.item() == pytest.approx(expected_loss.item(), rel = 1e-5) and nll == pytest.approx(expected_nll, rel = 1e-5)
    assert all(mx.allclose(mx.array(a), mx.array(b), rtol = 1e-5, atol = 1e-6).item() for a, b in zip(compiled_fields, reference_fields))

    actual, expected = model_snapshot(compiled), model_snapshot(reference)
    assert actual.keys() == expected.keys()
    for key in expected: assert mx.allclose(mx.array(actual[key]), mx.array(expected[key]), rtol = 1e-5, atol = 1e-6).item(), key

def test_batch_begin_builds_step_per_size(model_init, spy):
    model = model_init()
    traced = spy(model.blocks[0], 'batch_call')

    model.batch_begin(2)
    first = model._batch_grads
    for _ in range(3): model.batch_train_step([65, 66], [66, 67], [1.0, 1.0])
    model.batch_end()
    assert model._batch_grads is None

    model.batch_begin(3)
    assert model._batch_grads is not first
    model.batch_train_step([65, 66, 67], [66, 67, 68], [1.0, 1.0, 1.0])
    assert len(traced) == 2     # each batch size traces once, and later updates replay the trace

def test_failed_batch_trace_keeps_parameters(model_init, model_snapshot, monkeypatch):
    from tmt.util.validation import ValidationError

    model = model_init()
    before = model_snapshot(model)
    model.batch_begin(2)
    batch_loss = model.loss.batch_loss
    monkeypatch.setattr(model.loss, 'batch_loss', lambda fields, terms: (batch_loss(fields, terms)[0], mx.zeros((3, ))))

    # the failed trace must not leave placeholder parameters behind
    with pytest.raises(ValidationError, match = 'per-row nll'): model.batch_train_step([65, 66], [66, 67], [1.0, 1.0])
    assert model_snapshot(model) == before
