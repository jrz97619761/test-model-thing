from __future__ import annotations
import json
import re
from pathlib import Path

import pytest

import helpers.util as helpers
from helpers.blocks import NarrowOutput, NaNOutput
from helpers.cli import INTERVALS, SAMPLE, SWEEP

from tmt.model.blocks import BLOCKS
from tmt.util.base.types import Entry

from tmt.runtime import sweep

## sweep ##

@pytest.mark.parametrize(('extra', 'expected'), [
    ((), (('data/train/**', 'data/eval/**', 'data/dev/**'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
    ((
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin', '--name', 'candidate', '--steps', '3', '--length', '9',
        '--intervals', '2', '3', '4', '5', '--sample', 'abc', '8', '6',
    ), (('train.bin', 'eval.bin', 'dev.bin'), 'candidate', 3, (2, 3, 4, 5), ('abc', 8, 6), 9)),
    (('--eval-data', 'eval.bin'), (('data/train/**', 'eval.bin', 'data/dev/**'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
    (('--dev-data', 'dev.bin'), (('data/train/**', 'data/eval/**', 'dev.bin'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
], ids = ['defaults', 'options', 'eval', 'dev'])
def test_sweep_dispatch(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    mock_data: helpers.MockData, record_call_helper: helpers.RecordCallHelper,
    extra: helpers.CLIArgs, expected: tuple[str | int | tuple[str | int, ...], ...]
):
    mock_data('train', 'eval', 'dev')
    calls = record_call_helper(sweep, 'sweep', sweep.SweepOutcome(None, 0))
    base_workspace.mkdir('results')  # which the mocked sweep does not write, and the summary reads
    
    result = run_cli('sweep', 'grid.json', 'model.json', 'results', '7', *extra)
    assert result.zero(), result.stderr

    data, name, steps, intervals, sample, length = expected
    (args, kwargs), = calls

    settings, callback, keep_going, resume = args
    assert callable(callback) and not kwargs
    assert settings == sweep.SweepSettings(
        *data, Path(base_workspace.grid), Path(base_workspace.config), Path('results'),
        name, 7, steps, intervals, sample, length
    )
    assert (keep_going, resume) == (False, False)

def test_sweep_prints_ranking(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('grid.json', json.dumps({'core': {'dim': [4, 8]}, 'seed': [11, 22]}))

    result = run_cli(*SWEEP)
    assert result.zero(), result.stderr

    header, *rows, by_dim, best = result.stdout.splitlines()
    rows = [dict(zip(('run', 'status', 'step', 'params', 'eval', 'best', 'dev'), row.replace(',', '').split())) for row in rows]

    scores = [float(row['dev']) for row in rows]
    assert 'dev bpb' in header and len(rows) == 4 and scores == sorted(scores)
    assert by_dim.startswith('By core.dim: ') and by_dim.count('(n=2)') == 2
    means = [float(mean) for mean in re.findall(r'= ([\d.]+)', by_dim)]
    assert means == sorted(means)
    assert best == f'Best: {base_workspace.resolve(f'{rows[0]['run']}/{Path(rows[0]['run']).name}.safetensors')}'

def test_sweep_keep_going_exits_with_failures(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(NarrowOutput, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['broken'], ['tmt0']]}}))

    result = run_cli(*SWEEP, '--keep-going')
    assert result.code == 1, result.stderr
    assert 'Sweep finished in' in result.stderr and 'Sweep finished with 1 failed candidate(s)' in result.stderr
    assert result.stdout.splitlines()[-1].endswith('model_0002.safetensors')

## resume ##

def test_sweep_resume_reuses_reporting_settings(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(*SWEEP, '--intervals', '7', '8', '9', '6', '--sample', 'a b', '5', '2')
    assert result.zero(), result.stderr

    base_workspace.write('out/results.jsonl', base_workspace.read('out/results.jsonl').splitlines()[0] + '\n')

    result = run_cli(*SWEEP, '--resume')
    assert result.zero(), result.stderr
    assert "--intervals 7 8 9 6 --sample 'a b' 5 2" in result.stderr

    for path in ('out/sweep.json', 'out/model_0002/manifest/model_0002/manifest.json'):
        record = json.loads(base_workspace.read(path))
        assert record['intervals'] == {'log': 7, 'save': 8, 'eval': 9, 'sample': 6}
        assert record['sampling'] == {'prompt': 'a b', 'seed': 5, 'length': 2}

## dry run ##

def test_sweep_dry_run(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(NarrowOutput, ''))
    monkeypatch.setitem(BLOCKS, 'nan', Entry(NaNOutput, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['tmt0'], ['broken'], ['nan']]}, 'seed': [11]}))

    result = run_cli(*SWEEP, '--dry-run')
    assert result.code == 1, result.stderr
    assert 'SEED 7 is unused' in result.stderr

    rows = result.stdout.splitlines()
    assert rows[1].rstrip().endswith('ok') and "FAIL: Block 'broken' (layer 0)" in rows[2]
    assert rows[3].rstrip().endswith('WARN: Loss is nan')
    assert rows[-1] == '1 of 3 candidates failed. Nothing was trained.'
    assert not base_workspace.exists('out')

def test_sweep_warns_about_set_on_a_gridded_setting(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('grid.json', json.dumps({'core': {'dim': [4, 8]}}))

    result = run_cli(*SWEEP, '--dry-run', '--steps', '7', '--set', 'core.dim=12', '--set', 'core.layers=1')
    assert result.zero(), result.stderr

    assert '--set core.dim has no effect' in result.stderr and '--set core.layers' not in result.stderr
    assert '2 candidates passed, 14 training steps to run' in result.stdout
