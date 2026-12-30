from __future__ import annotations
import json
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING
if TYPE_CHECKING: from tmt.model.model import Model

import pytest

import helpers.util as helpers

## helpers ##

def run_script(script: str, *args: str, cwd: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, '-c', script, *args], cwd = cwd, capture_output = True, text = True, timeout = 20)

def assert_interrupted(result: subprocess.CompletedProcess[str]):
    assert result.returncode == -signal.SIGINT, result.stderr
    assert result.stderr.splitlines().count('TMT interrupted.') == 1
    assert 'Traceback' not in result.stderr

## help workflow ##

def test_module_help(mock_workspace: helpers.MockWorkspace):
    result = subprocess.run([sys.executable, '-m', 'tmt', 'train', '--help'], cwd = mock_workspace.cwd, capture_output = True, text = True, timeout = 20)

    assert result.returncode == 0, result.stderr
    assert all(name in result.stdout for name in ('Usage', 'start', 'resume', 'inspect'))

    assert list(mock_workspace.iterdir()) == []

## train workflow ##

@pytest.mark.parametrize('use_bpe', [False, True], ids = ['byte', 'bpe'])
def test_train_workflow(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    use_bpe: bool
):
    from tmt.runtime import checkpoint

    document = b'ABABC'
    base_workspace.write('train.bin', document)
    base_workspace.write('eval.bin', document)

    options = ('--steps', '2', '--data', 'train.bin', '--eval-data', 'eval.bin')
    merges = [(65, 66)] if use_bpe else None

    bpe = ()
    tokenizer = 'tokenizer.json'

    if use_bpe:
        base_workspace.write(tokenizer, json.dumps({'merges': merges}))
        bpe = ('--bpe', tokenizer)

    def run(*args):
        result = run_cli(*args)
        assert result.zero(), result.stderr
        return result.stdout

    run('train', 'start', 'model.json', '11', '--run', 'tiny', *options, *bpe)

    saved = base_workspace.get('runs/tiny/model.safetensors')
    assert json.loads(run('train', 'inspect', str(saved)))['opt_step'] == 2

    if use_bpe: base_workspace.unlink(tokenizer)

    run('train', 'resume', str(saved), '11', *options)
    info = json.loads(run('train', 'inspect', str(saved)))

    assert info['opt_step'] == 4
    assert info['run'] == {'status': 'complete', 'seed': 11, 'completed': 2}

    loaded, _ = checkpoint.load(saved)
    assert loaded.tokenizer.mergelist() == merges

    if use_bpe: assert loaded.tokenizer.encode(document) == [257, 257, 67]

    run('bench', 'eval', str(saved), 'eval.json', '--data', 'eval.bin', '--window', '1', '--window', '2')
    score = json.loads(base_workspace.read('eval.json'))

    assert score['full']['scored_bytes'] == (3 if use_bpe else 4)
    assert [row['window'] for row in score['windows']] == [1, 2]

    run('generate', str(saved), 'sample.bin', 'AB', '11', '--length', '3', '--temp', '0.75')
    assert len(base_workspace.read('sample.bin', binary = True)) <= 3

@pytest.mark.parametrize('name', ['SIGINT', 'SIGTERM'])
@pytest.mark.parametrize('entry', ['module', 'main'])
def test_train_interrupted(
    base_workspace: helpers.MockWorkspace,
    model_create: helpers.CreateModel, model_snapshot: helpers.SnapshotModel,
    name: str, entry: str
):
    from tmt.runtime import checkpoint

    script = '''
import runpy
import signal
import sys

from tmt.model.model import Model

original = Model.train_step
requested_signal = getattr(signal, sys.argv[1])

def interrupt(self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    signal.raise_signal(requested_signal)
    return result

Model.train_step = interrupt
entry = sys.argv[2]
sys.argv = ['tmt', *sys.argv[3:]]
if entry == 'module':
    runpy.run_module('tmt', run_name = '__main__')
else:
    from tmt.cli.cli import main
    main()
'''

    base_workspace.write('train.bin', b'ABC')

    assert_interrupted(run_script(
        script, name, entry, 'train', 'start', 'model.json', '11',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'interrupted', '--steps', '3', cwd = base_workspace.cwd
    ))

    run = base_workspace.set_cwd('runs/interrupted')
    record = json.loads(run.read('manifest/model/manifest.json'))

    assert record['run']['status'] == 'interrupted'
    assert record['progress'] == {'completed': 1, 'opt': {'initial': 0, 'current': 1}}

    loaded, _ = checkpoint.load(run.get('model.safetensors'))

    expected: Model = model_create()
    expected.train_step((65, 66, False))

    assert model_snapshot(loaded) == model_snapshot(expected)

## bench workflow ##

@pytest.fixture
def benchmark_args(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> helpers.CLIArgs:
    from tmt.runtime import benchmark

    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'ABC', ))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, ))

    return ('bench', 'bench', str(checkpoint), 'benchmark.json', '11')

def test_benchmark_workflow(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    benchmark_args: helpers.CLIArgs
):
    base_workspace.write('cola.tsv', 'toy\t1\t\tWe run.\ntoy\t0\t\tRuns we.\n')
    
    result = run_cli(*benchmark_args, '--data', 'cola.tsv')
    assert result.zero(), result.stderr

    result = json.loads(base_workspace.read('benchmark.json'))
    assert result['bpb']['full']['scored_bytes'] == 2

    epoch, = result['cola']
    assert epoch['epoch'] == 1

    for part in ('train', 'held'):
        assert sum(epoch[part][name] for name in ('tp', 'tn', 'fp', 'fn')) == 1

def test_benchmark_invalid_cola(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    benchmark_args: helpers.CLIArgs
):
    base_workspace.write('bad.tsv', 'toy\t2\t\tWe run.\n')

    result = run_cli(*benchmark_args, '--data', 'bad.tsv')
    assert result.check(helpers.CLIResult(1, stderr = 'Expected valid values in \'0\', \'1\' for CoLA row label, instead of unknown value 2'))
    assert result.notraceback()

    assert not base_workspace.exists('benchmark.json')

def test_benchmark_interrupted(mock_workspace: helpers.MockWorkspace):
    script = '''
import runpy
import sys

from tmt.runtime import checkpoint

def interrupt(*args, **kwargs): raise KeyboardInterrupt

checkpoint.load = interrupt
sys.argv = ['tmt', 'bench', 'bench', 'model.safetensors', 'score.json', '11']
runpy.run_module('tmt', run_name = '__main__')
'''

    mock_workspace.write(mock_workspace.checkpoint, b'')
    mock_workspace.mkdir('data/cola')
    mock_workspace.write('data/cola/dev.tsv', 'toy\t1\t\tWe run.\n')

    assert_interrupted(run_script(script, cwd = mock_workspace.cwd))
    assert not mock_workspace.exists('score.json')
