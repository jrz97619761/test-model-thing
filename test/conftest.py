from __future__ import annotations
import pytest

# general

@pytest.fixture
def forbid_call():
    def fail(*args, **kwargs): pytest.fail('unexpected call before input validation')
    return fail

@pytest.fixture
def spy(monkeypatch):
    # wraps owner.name and returns the list of (args, result) for each call that returns
    def wrap(owner, name):
        calls, original = [], getattr(owner, name)

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append((args, result))
            return result

        monkeypatch.setattr(owner, name, wrapped)
        return calls

    return wrap

# model

@pytest.fixture
def model_settings():
    from tmt.runtime.checkpoint import DEFAULT_CONFIG
    return {**DEFAULT_CONFIG, 'dim': 4, 'layers': 1, 'spread': 4}

@pytest.fixture
def model_init(model_settings):
    from tmt.runtime.checkpoint import preserve_seed, seed
    from tmt.model.model import Model
    from tmt.model.blocks import Config

    def create(overrides: Config = {}, model_seed = 11, merges = None):
        with preserve_seed():
            seed(model_seed)
            return Model({**model_settings, **overrides}, merges)

    return create

@pytest.fixture
def model_snapshot():
    from mlx.utils import tree_flatten
    from tmt.model.model import Model

    def take(model: Model):
        tree = {
            'parameters': model.trainable_parameters(),
            'optimizer': model.optimizer.opt.state,
            'runtime': model.snapshot(),
        }
        return {name: value.tolist() for name, value in tree_flatten(tree)}

    return take

@pytest.fixture
def assert_snapshots_match():
    import mlx.core as mx

    # Outside Metal, MLX can round the same float32 training step differently depending on
    # where its input buffers came from (a loaded checkpoint or arrays computed in memory):
    # seen on CUDA and on the CPU of GitHub's Linux runners. The measured CUDA gap is at most
    # 1.2e-7 of each tensor's largest magnitude (one float32 ULP), so those backends allow
    # 1e-6 of that scale. On Metal, snapshots must match bit for bit.
    metal = mx.default_device() == mx.gpu and mx.metal.is_available()

    def flat(value):
        if isinstance(value, list): return [item for part in value for item in flat(part)]
        return [value]

    def check(actual, expected):
        if metal:
            assert actual == expected
            return
        assert actual.keys() == expected.keys()
        for name in expected:
            values = flat(expected[name])
            scale = max((abs(value) for value in values), default = 0)
            assert flat(actual[name]) == pytest.approx(values, rel = 0, abs = 1e-6 * scale), name

    return check