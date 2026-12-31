from __future__ import annotations
import json

import pytest

import helpers.util as helpers
from helpers.blocks import DeadWeight, NaNOutput, NaNGradient, FadesTrace, StaleTraces, UnsavedCount, NoisyGradient, Forgetful

from tmt.model.blocks import BLOCKS, Block
from tmt.util.base.types import Entry

def test_check_passes(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli('check', 'model.json', '--traces', '--steps', '2', '--format', 'json')
    assert result.zero(), result.stderr

    report = json.loads(result.stdout)
    assert [finding['status'] for finding in report['findings']] == ['ok', 'ok']
    assert report['params']['total'] == sum(report['params'][part] for part in ('encoder', 'blocks', 'decoder'))
    assert report['updates_per_sec'] > 0 and report['peak_memory'] > 0
    assert min(report['traces'].values()) > 0.999

    text = run_cli('check', 'model.json', '--traces', '--steps', '2').stdout
    assert 'stack: tmt0 x1, loss: tmt0' in text and 'trace vs full BPTT (cosine): all 1.00' in text

def test_check_accepts_a_block_that_adds_noise(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'noisy', Entry(NoisyGradient, ''))

    result = run_cli('check', 'model.json', '--set', 'modules.block=["noisy"]', '--steps', '2')
    assert result.zero(), result.stdout

@pytest.mark.parametrize(('block', 'message'), [
    (DeadWeight, 'no gradient: blocks.0.unused.bias, blocks.0.unused.weight'),
    (NaNOutput, 'training: Loss is nan'),
    (Forgetful, 'reset: Output after reset depends on what came before it'),
    (NaNGradient, 'training: Gradient of blocks.0.side.weight is not finite'),
    (FadesTrace, 'frozen step: A frozen step changed blocks.0.decaytrace'),
    (StaleTraces, 'snapshot/restore: Restoring a snapshot does not bring back blocks.0.decaytrace'),
    (UnsavedCount, 'checkpoint round trip: Training after loading leaves different parameters.'),
], ids = ['dead-weight', 'nan', 'reset', 'nan-gradient', 'frozen-trace', 'stale-restore', 'unsaved-training'])
def test_check_finds_broken_blocks(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    block: type[Block], message: str
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(block, ''))

    result = run_cli('check', 'model.json', '--set', 'modules.block=["broken"]', '--steps', '2')

    assert result.code == 1, result.stderr
    assert any(line.startswith('FAIL') and message in line for line in result.stdout.splitlines()), result.stdout
    assert set(base_workspace.iternames()) == {'model.json', 'grid.json', 'train.bin', 'eval.bin', 'dev.bin'}
