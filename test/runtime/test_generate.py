from __future__ import annotations
import random

import mlx.core as mx
import pytest

import helpers.util as helpers

from tmt.model.tokenizers import BPE
from tmt.runtime import runtime
from tmt.util import progress
from tmt.util.base.errors import TMTError


class ScriptedModel:
    def __init__(self, tokens: list[int]):
        self.tokenizer = BPE([[97, 98]])
        self.config = helpers.MockConfig().config
        self.state = [42]
        self.tokens = iter(tokens)
        self.calls = 0

    def snapshot(self): return list(self.state)
    def restore(self, state: list[int]): self.state = state
    def evaluate(self): pass
    def reset(self): self.state = []

    def step(self, token: mx.array, frozen: bool = False):
        assert frozen
        self.state.append(int(token.item()))
        return None, (mx.zeros((258,)), None)

    def sample(self, logits: mx.array, key: mx.array | None = None):
        self.calls += 1
        return mx.array(next(self.tokens))

@pytest.mark.parametrize((
    'length', 'generate_tokens', 'sample_tokens', 'expected', 'generate_state', 'sample_state'
), [
    (3, [257, 257, 257], [257, 257], b'aba', [257, 257, 257, 257], [42]),
    (0, [], [], b'', [257], [257]),
    (9, [256], [256], b'', [257], [42]),
    (9, [257, 256], [257, 256], b'ab', [257, 257], [42]),
], ids = ['truncate', 'zero', 'stop-first', 'stop-later'])
def test_generation_and_sample_limits(
    length: int, generate_tokens: list[int], sample_tokens: list[int], expected: bytes,
    generate_state: list[int], sample_state: list[int]
):
    model = ScriptedModel(generate_tokens)
    assert runtime.generate(model, 'ab', length, 11, temp = 0.75) == expected
    assert model.state == generate_state
    assert model.calls == len(generate_tokens)

    model = ScriptedModel(sample_tokens)
    model.state = sample_state.copy()
    assert runtime.sample(model, 'ab', length, 11) == expected
    assert model.state == sample_state
    assert model.calls == len(sample_tokens)

@pytest.mark.parametrize(('prompt', 'steps', 'seed', 'temp', 'message'), [
    ('', 1, 11, 0.75, 'Prompt'),
    ('\udcff', 1, 11, 0.75, "invalid UTF8 text: Prompt"),
    ('a', -1, 11, 0.75, 'Generation length'),
    ('a', 1, -1, 0.75, 'Seed'),
    ('a', 1, 2 ** 64, 0.75, 'Seed'),
    ('a', 1, 11, float('nan'), 'Temperature'),
    ('a', 1, 11, float('inf'), 'Temperature'),
    ('a', 1, 11, -float('inf'), 'Temperature'),
], ids = ['prompt', 'prompt-utf8', 'length', 'seed-low', 'seed-high', 'nan', 'inf', 'neg-inf'])
def test_generate_rejects_invalid_input_before_model_work(
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    prompt: str, steps: int, seed: int, temp: float, message: str
):
    model = ScriptedModel([])
    monkeypatch.setattr(model, 'reset', forbid_call)
    with pytest.raises(TMTError, match = message):
        runtime.generate(model, prompt, steps, seed, temp)

@pytest.mark.parametrize('seed', [-1, 2 ** 64], ids = ['low', 'high'])
def test_sample_validates_seed_before_snapshot(
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: int
):
    model = ScriptedModel([])
    monkeypatch.setattr(model, 'snapshot', forbid_call)
    with pytest.raises(TMTError, match = 'sampling seed'):
        runtime.sample(model, 'a', 1, seed)

def test_generate_seed_and_caller_rng(monkeypatch: pytest.MonkeyPatch):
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

def test_effective_temperature_floor(model_create: helpers.CreateModel, monkeypatch: pytest.MonkeyPatch):
    model = model_create()
    seen = []

    def categorical(logits, key = None):
        seen.append(logits.tolist())
        return mx.array(65)

    monkeypatch.setattr(mx.random, 'categorical', categorical)
    logits = mx.arange(257).astype(mx.float32) / 256
    for temp in (0.0, 0.05, 0.1):
        model.config = model.config.replace('hparams', temp = temp)
        assert model.sample(logits).item() == 65
    expected = (logits / 0.1).tolist()
    for actual in seen:
        assert actual == pytest.approx(expected)

    model = model_create()
    monkeypatch.setattr(model, 'sample', lambda logits: mx.array(256))
    assert runtime.generate(model, 'a', 1, 11, temp = 0.0) == b''
    assert model.config.hparams.temp == 0.0

@pytest.mark.parametrize(('tokens', 'expected', 'counts'), [
    ([257, 257, 257], b'aba', [2, 3, 3]), ([257, 256], b'ab', [2]),
], ids = ['full', 'stop-early'])
def test_generate_progress(tokens: list[int], expected: bytes, counts: list[int]):
    events = []

    assert runtime.generate(ScriptedModel(tokens), 'ab', 3, 11, callback = events.append) == expected
    assert events == [
        progress.Progress('reading prompt'),
        *(progress.Progress(count = progress.Count('byte', done, 3)) for done in counts)
    ]
