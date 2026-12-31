'''Blocks that break a contract on purpose, for tests that register them.'''
from __future__ import annotations

from tmt.model.blocks import TMT0Block, FwdOutput

class NarrowOutput(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x[:2], states, saved)
