'''Blocks for tests to register. Most break a contract on purpose.'''
from __future__ import annotations

import random

import mlx.core as mx
import mlx.nn as nn

from tmt.model.blocks import Block, TMT0Block, FwdOutput
from tmt.util import configs

class NarrowOutput(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x[:2], states, saved)

class Changed(TMT0Block):
    '''Works as TMT0Block does, from other source code.'''

class DeadWeight(TMT0Block):
    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.unused = nn.Linear(config.core.dim, config.core.dim)

class NaNOutput(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x * mx.nan, states, saved)

class NaNGradient(TMT0Block):
    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.side = nn.Linear(config.core.dim, 1, bias = False)

    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        output.grads['side']['weight'] = output.grads['side']['weight'] + mx.nan
        return output

class FadesTrace(TMT0Block):
    def commit(self, states, traces):
        super().commit(states, traces)
        if not traces: self.decaytrace = self.decaytrace * 0.5

class StaleTraces(TMT0Block):
    def restore(self, fields):
        for name in self.statefields: setattr(self, name, fields[name])

class UnsavedCount(TMT0Block):
    '''Halves a gradient on its second training step, by a count that is not saved.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self._steps = [0]

    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        self._steps[0] += 1
        if self._steps[0] == 2: output.grads['decay'] = output.grads['decay'] / 2
        return output

class NoisyGradient(TMT0Block):
    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        output.grads['decay'] = output.grads['decay'] + mx.random.normal(output.grads['decay'].shape) * random.random()
        return output

class Forgetful(Block):
    '''Counts its calls in a field that reset leaves alone.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.seen = mx.zeros(())
        self.freezeall()

    @property
    def statefields(self): return ('seen', )

    def reset(self) -> None: pass

    def __call__(self, inputs, probe):
        return FwdOutput(inputs['x'] + self.seen, {'seen': self.seen + 1}, {})
