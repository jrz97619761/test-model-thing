import random

import mlx.core as mx
import pytest

from tmt.model.tokenizers import BPE
from tmt.runtime import runtime
from tmt.util.validation import ValidationError


class ScriptedModel:
    def __init__(self, tokens):
        self.tokenizer = BPE([[97, 98]])
        self.config = {'temp': 0.75}
        self.state = [42]
        self.tokens = iter(tokens)
        self.calls = 0

    def snapshot(self): return list(self.state)
    def restore(self, state): self.state = state
    def evaluate(self): pass
    def reset(self): self.state = []

    def step(self, token, frozen = False):
        assert frozen
        self.state.append(int(token.item()))
        return None, (mx.zeros((258,)), None)

    def sample(self, logits, key = None):
        self.calls += 1
        return mx.array(next(self.tokens))


def test_generation_and_sample_truncate_decoded_bytes():
    model = ScriptedModel([257, 257, 257])
    assert runtime.generate(model, 'ab', 3, 11, temp = 0.75) == b'aba'
    assert model.state == [257, 257, 257, 257]

    model = ScriptedModel([257, 257])
    assert runtime.sample(model, 'ab', 3, 11) == b'aba'
    assert model.state == [42]
    assert model.calls == 2

    model = ScriptedModel([])
    assert runtime.generate(model, 'ab', 0, 11, temp = 0.75) == b''
    assert model.calls == 0
    assert runtime.sample(model, 'ab', 0, 11) == b''
    assert model.state == [257]


@pytest.mark.parametrize(('tokens', 'expected', 'steps'), [
    ([256], b'', [257]),
    ([257, 256], b'ab', [257, 257]),
], ids = ['immediate', 'later'])
def test_stop_ends_generation_and_sample(tokens, expected, steps):
    model = ScriptedModel(tokens)
    assert runtime.generate(model, 'ab', 9, 11, temp = 0.75) == expected
    assert model.state == steps
    assert model.calls == len(tokens)

    model = ScriptedModel(tokens)
    assert runtime.sample(model, 'ab', 9, 11) == expected
    assert model.state == [42]
    assert model.calls == len(tokens)


@pytest.mark.parametrize(('prompt', 'steps', 'seed', 'temp', 'message'), [
    ('', 1, 11, 0.75, 'prompt'),
    ('a', -1, 11, 0.75, 'length'),
    ('a', 1, -1, 0.75, 'seed'),
    ('a', 1, 2 ** 64, 0.75, 'seed'),
    ('a', 1, 11, -0.1, 'temperature'),
    ('a', 1, 11, float('nan'), 'temperature'),
    ('a', 1, 11, float('inf'), 'temperature'),
    ('a', 1, 11, -float('inf'), 'temperature'),
], ids = ['prompt', 'length', 'seed-low', 'seed-high', 'negative', 'nan', 'inf', 'neg-inf'])
def test_generate_rejects_invalid_input_before_model_work(prompt, steps, seed, temp, message, monkeypatch, forbid_call):
    model = ScriptedModel([])
    monkeypatch.setattr(model, 'reset', forbid_call)
    with pytest.raises(ValidationError, match = message):
        runtime.generate(model, prompt, steps, seed, temp)


@pytest.mark.parametrize('seed', [-1, 2 ** 64], ids = ['low', 'high'])
def test_sample_validates_seed_before_snapshot(seed, monkeypatch, forbid_call):
    model = ScriptedModel([])
    monkeypatch.setattr(model, 'snapshot', forbid_call)
    with pytest.raises(ValidationError, match = 'sampling seed'):
        runtime.sample(model, 'a', 1, seed)


def test_generate_seed_and_caller_rng(monkeypatch):
    model = ScriptedModel([])
    monkeypatch.setattr(model, 'sample', lambda logits, key = None: mx.random.randint(0, 256, (), key = key))
    random.seed(91)
    mx.random.seed(92)
    python_state = random.getstate()
    mlx_state = mx.array(mx.random.state[0])
    mx.eval(mlx_state)

    first = runtime.generate(model, 'ab', 16, 11, temp = 0.75)
    assert random.getstate() == python_state
    assert mx.array_equal(mx.random.state[0], mlx_state).item()
    assert runtime.generate(model, 'ab', 16, 11, temp = 0.75) == first
    assert runtime.generate(model, 'ab', 16, 12, temp = 0.75) != first
    assert random.getstate() == python_state
    assert mx.array_equal(mx.random.state[0], mlx_state).item()


def test_effective_temperature_floor(model_init, monkeypatch):
    model = model_init()
    seen = []

    def categorical(logits, key = None):
        seen.append(logits.tolist())
        return mx.array(65)

    monkeypatch.setattr(mx.random, 'categorical', categorical)
    logits = mx.arange(257).astype(mx.float32) / 256
    for temp in (0.0, 0.05, 0.1):
        model.config['temp'] = temp
        assert model.sample(logits).item() == 65
    expected = (logits / 0.1).tolist()
    for actual in seen:
        assert actual == pytest.approx(expected)

    model = model_init()
    monkeypatch.setattr(model, 'sample', lambda logits: mx.array(256))
    assert runtime.generate(model, 'a', 1, 11, temp = 0.0) == b''
    assert model.config['temp'] == 0.0
