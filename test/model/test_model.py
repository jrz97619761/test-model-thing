from __future__ import annotations
import pytest

import mlx.core as mx

import math
import random

import helpers.util as helpers

from tmt.model.model import Model
from tmt.model.losses import LOSSES, Loss
from tmt.util.base.errors import TMTError

@pytest.mark.parametrize(('merges', 'vocab'), [(None, 257), ([[97, 98]], 258)], ids = ['bytes', 'bpe'])
def test_model_fills_vocab_from_tokenizer(merges: list[list[int]] | None, vocab: int):
    settings = helpers.MockConfig().config
    assert settings.core.vocab is None

    model = Model(settings, merges)
    assert model.config == settings.replace('core', vocab = vocab)
    assert model.tokenizer.size == vocab
    assert model.encoder.embed.weight.shape == (vocab, 4)

def test_model_rejects_mismatched_vocab(
    model_create: helpers.CreateModel, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    import tmt.model.model as module

    monkeypatch.setattr(module, 'Encoder', forbid_call)
    with pytest.raises(TMTError, match = 'config\\.core\\.vocab is 258, but the tokenizer has 257 tokens'):
        model_create({'core.vocab': 258})

def test_model_rejects_unknown_block_in_pattern(model_create: helpers.CreateModel):
    with pytest.raises(TMTError, match = "unknown key 'missing'"):
        model_create({'modules.block': ['tmt0', 'missing'], 'core.layers': 2})

@pytest.mark.parametrize(('layers', 'block', 'message'), [
    (3, ('tmt0', 'tmt0'), 'config\\.core\\.layers \\(3\\) should be a multiple of the length of config\\.modules\\.block \\(2\\)'),
    (1, (), 'config\\.modules\\.block should name at least one block'),
], ids = ['remainder', 'empty'])
def test_model_rejects_code_built_pattern(layers: int, block: tuple[str, ...], message: str):
    # replace skips parse, so Model must check the pattern rather than drop layers or divide by zero
    config = helpers.MockConfig().config.replace('core', layers = layers).replace('modules', block = block)
    with pytest.raises(TMTError, match = message): Model(config)

def test_model_recurrence(model_create: helpers.CreateModel):
    model: Model = model_create({'modules.block': ['tmt0']})
    model.reset()

    layer = model.blocks[0]
    byte = mx.array(65)

    encoded = model.encoder(byte)
    decay = mx.sigmoid(layer.decay)

    expected_state = mx.array(encoded)
    first, _ = model.step(byte, frozen = True)
    assert mx.allclose(first.states[0]['states'], expected_state, atol = 1e-06).item()

    expected_state = decay * expected_state + encoded
    second, _ = model.step(byte, frozen = True)
    assert mx.allclose(second.states[0]['states'], expected_state, atol = 1e-06).item()

def test_model_loss(model_create: helpers.CreateModel):
    model: Model = model_create()
    lossfn: Loss = LOSSES[model.config.modules.loss].cls(model.config)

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

def test_model_stop_token(model_create: helpers.CreateModel):
    model: Model = model_create({'modules.loss': 'ceonly'})
    logits, stop = model.decoder(mx.zeros((model.config.core.dim, )))

    assert logits.shape == (257, )
    assert float(stop.item()) == pytest.approx(float(mx.softmax(logits)[256].item()))
    assert 'stop' not in model.decoder.parameters()

    forced = mx.full((257, ), -100.0)
    forced[256] = 100.0
    assert int(model.sample(forced).item()) == 256

    x = mx.zeros((model.config.core.dim, ))
    expected = float((-forced[256] + mx.logsumexp(forced)).item())

    loss = model.loss.loss({
        'x': x, 'output': forced,
        'target': mx.array(256), 'target_emb': mx.stop_gradient(model.encoder(mx.array(256)))
    }, {})
    assert float(loss.item()) == pytest.approx(expected)

def test_model_train_step(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel):
    model: Model = model_create()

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

def test_optimizer_traces_once(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel):
    model: Model = model_create()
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
