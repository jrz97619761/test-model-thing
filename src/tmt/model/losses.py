from __future__ import annotations

import mlx.core as mx

from typing import ClassVar

from tmt.util import configs
from tmt.util.base.types import Entry, Fields

# base class

class Loss:
    nll: str | None = None  # name of the metric that holds next-token cross-entropy in nats, or None
    customtype: ClassVar[type[configs.CustomConfig] | None] = None  # the config.custom format this loss reads, if any

    def __init__(self, config: configs.Config) -> None:
        self.config = config
        self.custom = config.read(self.customtype, 'loss')

    def loss(self, fields: Fields, metrics: Fields) -> mx.array: return mx.array(0.0)

# implementations

class CEOnlyLoss(Loss):
    nll = 'ce'

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        output, target = fields['output'], fields['target']

        if target is not None: metrics['ce'] = -output[target] + mx.logsumexp(output)
        else: metrics['ce'] = mx.array(0.0)

        return metrics['ce']

class TMT0Loss(Loss):
    nll = 'crossentropy'

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb = fields['x'], fields['output'], fields['target'], fields['target_emb']

        loss = metrics['variance'] = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x) + 1e-4))
        
        metrics['latentpred'] = mx.mean(mx.square(x - target_emb))
        metrics['crossentropy'] = -output[target] + mx.logsumexp(output)

        loss = loss + metrics['latentpred']
        loss = loss - output[target] + mx.logsumexp(output) # keep this order - reyvvon

        return loss

# register

LOSSES: dict[str, Entry] = {
    'ceonly': Entry(CEOnlyLoss, 'Crossentropy loss.'),
    'tmt0': Entry(TMT0Loss, 'Combination of crossentropy, variance, and latent prediction loss.')
}
