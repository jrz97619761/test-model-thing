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

def default_signals() -> None:
    # a test runner may be ignoring these, which a child would inherit
    for signum in (signal.SIGINT, signal.SIGHUP): signal.signal(signum, signal.SIG_DFL)

def run_script(script: str, *args: str, cwd: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-c', script, *args], cwd = cwd, capture_output = True, text = True, timeout = 20,
        preexec_fn = default_signals
    )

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

@pytest.mark.parametrize('name', ['SIGINT', 'SIGTERM', 'SIGHUP'])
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

## sweep workflow ##

SWEEP = ('sweep', 'grid.json', 'model.json', 'out', '5', '--steps', '1', '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin')

def test_sweep_terminated_between_candidates(base_workspace: helpers.MockWorkspace):
    script = '''
import signal
import sys

from tmt.runtime import sweep
from tmt.cli.cli import main

original = sweep.sweep_result

def terminate(*args):
    signal.raise_signal(signal.SIGTERM)
    return original(*args)

sweep.sweep_result = terminate
main()
'''

    result = run_script(script, *SWEEP, cwd = base_workspace.cwd)
    assert_interrupted(result)

    assert '--resume' in result.stderr
    assert json.loads(base_workspace.read('out/sweep.json'))['run']['status'] == 'interrupted'

def test_sweep_ranking_comes_before_the_failure_error(base_workspace: helpers.MockWorkspace):
    script = '''
from tmt.runtime import sweep
from tmt.cli.cli import main

original = sweep.sweep_run

def fail_first(candidate, *args):
    if candidate.index == 1: raise OSError('injected')
    return original(candidate, *args)

sweep.sweep_run = fail_first
main()
'''

    # both streams into one pipe, as with 2>&1, where stdout is buffered
    result = subprocess.run(
        [sys.executable, '-c', script, *SWEEP, '--keep-going'], cwd = base_workspace.cwd,
        stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 20
    )

    assert result.returncode == 1, result.stdout
    assert result.stdout.index('Best: ') < result.stdout.index('failed candidate')

## startup and exit ##

# what a command that only reads or explains has no use for
UNUSED = ('mlx.core', 'urllib.request', 'ssl')

@pytest.mark.parametrize(('argv', 'unused'), [
    (('--help', ), UNUSED), (('sweep', '--help'), UNUSED), (('runs', ), UNUSED), (('--version', ), ('mlx.core', ))
], ids = ['help', 'sweep-help', 'runs', 'version'])
def test_startup_does_not_load_mlx(
    mock_workspace: helpers.MockWorkspace, argv: helpers.CLIArgs, unused: tuple[str, ...]
):
    script = '''
import sys

unused = sys.argv.pop(1).split(',')
from tmt.cli.cli import main

try: main()
finally: print([name for name in unused if name in sys.modules], file = sys.stderr)
'''

    result = run_script(script, ','.join(unused), *argv, cwd = mock_workspace.cwd)
    assert result.returncode == 0 and result.stderr.splitlines()[-1] == '[]', result.stderr

# every command that needs mlx, with arguments that get it as far as loading it
MLX_COMMANDS = [
    ('train', 'start', 'model.json', '1'), ('train', 'resume', 'model.safetensors', '1'),
    ('train', 'inspect', 'model.safetensors'), ('train', 'list', 'block'), ('check', 'model.json'),
    ('config', 'grid', 'model.json'), ('bench', 'eval', 'model.safetensors', 'score.json'),
    ('bench', 'bench', 'model.safetensors', 'score.json', '1'),
    ('generate', 'model.safetensors', 'out.bin', 'x', '1'), ('sweep', 'grid.json', 'model.json', 'out', '1'),
]

@pytest.mark.parametrize('argv', MLX_COMMANDS, ids = lambda argv: ' '.join(argv[:2]))
def test_interrupt_while_mlx_loads_is_not_swallowed(base_workspace: helpers.MockWorkspace, argv: helpers.CLIArgs):
    # mlx can clear an interrupt raised while it loads, which this finder does in its place
    script = '''
import signal
import sys

class Swallow:
    def find_spec(self, name, *args):
        if name != 'mlx.core': return None

        try: signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt: pass

sys.meta_path.insert(0, Swallow())
from tmt.cli.cli import main
main()
'''

    base_workspace.write(base_workspace.checkpoint, b'')

    assert_interrupted(run_script(script, *argv, cwd = base_workspace.cwd))

@pytest.mark.parametrize('argv', [('train', '--help'), ('runs', '--format', 'json')], ids = ['help', 'data'])
def test_reader_closing_early(mock_workspace: helpers.MockWorkspace, argv: helpers.CLIArgs):
    process = subprocess.Popen(
        [sys.executable, '-m', 'tmt', *argv], cwd = mock_workspace.cwd, stdout = subprocess.PIPE, stderr = subprocess.PIPE
    )
    process.stdout.close()
    _, err = process.communicate(timeout = 20)

    assert process.returncode == 1 and b'BrokenPipeError' not in err and b'Traceback' not in err, err

def test_the_tmt_command_records_its_command_line(base_workspace: helpers.MockWorkspace):
    argv = ('train', 'start', 'model.json', '11', '--run', 'r', '--steps', '1', '--data', 'train.bin', '--eval-data', 'eval.bin')
    result = run_script('from tmt.cli.cli import main\nmain()', *argv, cwd = base_workspace.cwd)

    assert result.returncode == 0, result.stderr
    manifest = json.loads(base_workspace.read('runs/r/manifest/model/manifest.json'))
    assert manifest['environment']['command'] == ' '.join(('tmt', *argv))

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
