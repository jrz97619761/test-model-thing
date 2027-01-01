from __future__ import annotations
import pytest

import mlx.core as mx

import math
from typing import Any

from tmt.model.model import Model
from tmt.util.base import texts

import helpers.util as helpers

def rate(model: Model, step: int) -> float:
    return float(model.optimizer.lr(mx.array(step)).item())

def set_config(opt: tuple[Any, ...]) -> dict[str, Any]:
    if len(opt) == 3: opt = (*opt, None)
    return {'hparams': {
        'opt': {k: v for k, v in zip(('lower', 'upper', 'rate', 'warmup'), opt)},
        'temp': 0.75
    }}

def test_optimizer_linear_schedule(model_create: helpers.CreateModel):
    model: Model = model_create(set_config((4, 8, 1.0)))

    expected = {0: 1.0, 3: 1.0, 4: 0.775, 5: 0.55, 6: 0.325, 7: 0.1, 8: 0.1, 12: 0.1}
    for step, value in expected.items():
        assert rate(model, step) == pytest.approx(value, abs = 1e-6), f'step {step}'

def test_optimizer_warmup_ramp(model_create: helpers.CreateModel):
    model: Model = model_create(set_config((4, 8, 1.0, 2)))

    assert rate(model, 0) == pytest.approx(0.5, abs = 1e-6)
    assert rate(model, 1) == pytest.approx(1.0, abs = 1e-6)

    for step in (2, 3):
        assert rate(model, step) == pytest.approx(1.0, abs = 1e-6), f'step {step}'

def test_optimizer_zero_warmup(model_create: helpers.CreateModel):
    model: Model = model_create(set_config((4, 8, 1.0, 0)))

    assert rate(model, 0) == pytest.approx(1.0, abs = 1e-6)
    assert rate(model, 3) == pytest.approx(1.0, abs = 1e-6)
    assert rate(model, 7) == pytest.approx(0.1, abs = 1e-6)

def test_optimizer_cosine_decay(model_create: helpers.CreateModel):
    linear: Model = model_create(set_config((4, 8, 1.0)))
    cosine: Model = model_create(set_config((4, 8, 1.0, 2)))

    quarter = 0.1 + 0.45 * (1.0 + math.cos(math.pi * 0.25))
    assert rate(cosine, 4) == pytest.approx(quarter, abs = 1e-6)
    assert rate(cosine, 4) != pytest.approx(rate(linear, 4), abs = 1e-6)

    values = [rate(cosine, step) for step in range(3, 13)]
    assert values[0] == pytest.approx(1.0, abs = 1e-6)
    assert values[-1] == pytest.approx(0.1, abs = 1e-6)
    assert all(left >= right for left, right in zip(values, values[1:])), values

def test_optimizer_warmup_training(model_create: helpers.CreateModel):
    model: Model = model_create(set_config((2, 4, 0.01, 1)))

    loss, _ = model.train_step((65, 66, False))
    assert mx.isfinite(loss).item()
    assert int(model.optimizer.opt.state['step'].item()) == 1

@pytest.mark.parametrize(('warmup', 'message'), [
    (8, texts.VAL_NUMBER_BOUNDED('config.hparams.opt.warmup', 8, '< 8')),
    (-1, texts.VAL_NUMBER_POSITIVE('config.hparams.opt.warmup', -1, False)),
    (True, texts.VAL_INSTANCE('config.hparams.opt.warmup', bool, int | None)),
    (2.5, texts.VAL_INSTANCE('config.hparams.opt.warmup', float, int | None)),
], ids = ['at-end', 'negative', 'boolean', 'non-integer'])
def test_optimizer_invalid_warmup(model_create: helpers.CreateModel, warmup: int | float, message: str):
    with helpers.fails(message):
        model_create(set_config((4, 8, 1.0, warmup)))
