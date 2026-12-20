from __future__ import annotations
import pytest

import mlx.core as mx

import math

from tmt.model.model import Model
from tmt.util.validation import ValidationError

def rate(model: Model, step: int) -> float:
    return float(model.optimizer.lr(mx.array(step)).item())

def test_optimizer_linear_schedule(model_init):
    model: Model = model_init({'lr': (4, 8, 1.0)})

    expected = {0: 1.0, 3: 1.0, 4: 0.775, 5: 0.55, 6: 0.325, 7: 0.1, 8: 0.1, 12: 0.1}
    for step, value in expected.items():
        assert rate(model, step) == pytest.approx(value, abs = 1e-6), f'step {step}'

def test_optimizer_warmup_ramp(model_init):
    model: Model = model_init({'lr': (4, 8, 1.0, 2)})

    assert rate(model, 0) == pytest.approx(0.5, abs = 1e-6)
    assert rate(model, 1) == pytest.approx(1.0, abs = 1e-6)

    for step in (2, 3):
        assert rate(model, step) == pytest.approx(1.0, abs = 1e-6), f'step {step}'

def test_optimizer_zero_warmup(model_init):
    model: Model = model_init({'lr': (4, 8, 1.0, 0)})

    assert rate(model, 0) == pytest.approx(1.0, abs = 1e-6)
    assert rate(model, 3) == pytest.approx(1.0, abs = 1e-6)
    assert rate(model, 7) == pytest.approx(0.1, abs = 1e-6)

def test_optimizer_cosine_decay(model_init):
    linear: Model = model_init({'lr': (4, 8, 1.0)})
    cosine: Model = model_init({'lr': (4, 8, 1.0, 2)})

    quarter = 0.1 + 0.45 * (1.0 + math.cos(math.pi * 0.25))
    assert rate(cosine, 4) == pytest.approx(quarter, abs = 1e-6)
    assert rate(cosine, 4) != pytest.approx(rate(linear, 4), abs = 1e-6)

    values = [rate(cosine, step) for step in range(3, 13)]
    assert values[0] == pytest.approx(1.0, abs = 1e-6)
    assert values[-1] == pytest.approx(0.1, abs = 1e-6)
    assert all(left >= right for left, right in zip(values, values[1:])), values

def test_optimizer_warmup_training(model_init):
    model: Model = model_init({'lr': (2, 4, 0.01, 1)})

    loss, _ = model.train_step((65, 66, False))
    assert mx.isfinite(loss).item()
    assert int(model.optimizer.opt.state['step'].item()) == 1

@pytest.mark.parametrize(('warmup', 'message'), [
    (8, 'between 0 and'),
    (-1, 'between 0 and'),
    (True, 'boolean'),
    (2.5, 'of type int'),
], ids = ['at-end', 'negative', 'boolean', 'non-integer'])
def test_optimizer_invalid_warmup(model_init, warmup, message):
    with pytest.raises(ValidationError, match = message):
        model_init({'lr': (4, 8, 1.0, warmup)})
