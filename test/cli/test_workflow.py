import json
import os
import signal
import subprocess
import sys

import pytest

def run_plain(*argv, cwd):
    # Drop the variables that force color so stderr and help stay plain text
    env = {key: value for key, value in os.environ.items() if key not in ('GITHUB_ACTIONS', 'FORCE_COLOR', 'PY_COLORS')}
    return subprocess.run([sys.executable, *argv], cwd = cwd, env = env, capture_output = True, text = True, timeout = 20)

def run_script(script, *args, cwd):
    return run_plain('-c', script, *args, cwd = cwd)

def assert_interrupted(result):
    assert result.returncode == -signal.SIGINT, result.stderr
    assert result.stderr.splitlines().count('tmt: interrupted') == 1
    assert 'Traceback' not in result.stderr

@pytest.mark.parametrize('use_bpe', [False, True], ids = ['byte', 'bpe'])
def test_train_resume_workflow(workspace, run_cli, use_bpe):
    from tmt.runtime import checkpoint

    document = b'ABABC'
    (workspace / 'train.bin').write_bytes(document)
    (workspace / 'eval.bin').write_bytes(document)
    options = ('--steps', '2', '--data', 'train.bin', '--eval-data', 'eval.bin')
    merges = [(65, 66)] if use_bpe else None
    tokenizer = workspace / 'tokenizer.json'
    bpe = ()
    if use_bpe:
        tokenizer.write_text(json.dumps({'merges': merges}))
        bpe = ('--bpe', tokenizer.name)

    def run(*args):
        code, stdout, stderr = run_cli(*args)
        assert code == 0, stderr
        return stdout

    run('train', 'start', 'model.json', '11', '--run', 'tiny', *options, *bpe)
    saved = workspace / 'runs/tiny/model.safetensors'
    assert json.loads(run('train', 'inspect', str(saved)))['opt_step'] == 2

    if use_bpe: tokenizer.unlink()

    run('train', 'resume', str(saved), '11', *options)
    info = json.loads(run('train', 'inspect', str(saved)))
    assert info['opt_step'] == 4
    assert info['run'] == {'status': 'complete', 'seed': 11, 'completed': 2}
    loaded, _ = checkpoint.load(saved)
    assert loaded.tokenizer.mergelist() == merges
    if use_bpe: assert loaded.tokenizer.encode(document) == [257, 257, 67]

    run('bench', 'eval', str(saved), 'eval.json', '--data', 'eval.bin', '--window', '1', '--window', '2')
    score = json.loads((workspace / 'eval.json').read_text())
    assert score['full']['scored_bytes'] == (3 if use_bpe else 4)
    assert [row['window'] for row in score['windows']] == [1, 2]

    run('generate', str(saved), 'sample.bin', 'AB', '11', '--length', '3', '--temp', '0.75')
    assert len((workspace / 'sample.bin').read_bytes()) <= 3

@pytest.fixture
def benchmark_args(saved_model, monkeypatch):
    from tmt.runtime import benchmark

    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'ABC', ))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, ))
    return ('bench', 'bench', str(saved_model), 'benchmark.json', '11')

def test_benchmark_workflow(workspace, run_cli, benchmark_args):
    (workspace / 'cola.tsv').write_text('toy\t1\t\tWe run.\ntoy\t0\t\tRuns we.\n')
    code, _, stderr = run_cli(*benchmark_args, '--data', 'cola.tsv')
    assert code == 0, stderr
    result = json.loads((workspace / 'benchmark.json').read_text())
    assert result['bpb']['full']['scored_bytes'] == 2
    epoch, = result['cola']
    assert epoch['epoch'] == 1
    for part in ('train', 'held'):
        assert sum(epoch[part][name] for name in ('tp', 'tn', 'fp', 'fn')) == 1

def test_module_help(tmp_path):
    result = run_plain('-m', 'tmt', 'train', '--help', cwd = tmp_path)
    assert result.returncode == 0, result.stderr
    assert all(name in result.stdout for name in ('Usage', 'start', 'resume', 'inspect'))
    assert list(tmp_path.iterdir()) == []

@pytest.mark.parametrize('name', ['SIGINT', 'SIGTERM'])
@pytest.mark.parametrize('entry', ['module', 'main'])
def test_train_signal_saves_checkpoint(workspace, name, entry, model_init, model_snapshot):
    from tmt.runtime import checkpoint

    (workspace / 'train.bin').write_bytes(b'ABC')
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
    assert_interrupted(run_script(
        script, name, entry, 'train', 'start', 'model.json', '11',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'interrupted', '--steps', '3', cwd = workspace
    ))

    run = workspace / 'runs/interrupted'
    record = json.loads((run / 'manifest/model/manifest.json').read_text())
    assert record['run']['status'] == 'interrupted'
    assert record['progress'] == {'completed': 1, 'opt': {'initial': 0, 'current': 1}}
    loaded, _ = checkpoint.load(run / 'model.safetensors')
    expected = model_init()
    expected.train_step((65, 66, False))
    assert model_snapshot(loaded) == model_snapshot(expected)

def test_benchmark_rejects_bad_cola_without_output(workspace, run_cli, benchmark_args):
    (workspace / 'bad.tsv').write_text('toy\t2\t\tWe run.\n')
    code, _, stderr = run_cli(*benchmark_args, '--data', 'bad.tsv')
    assert code == 1
    assert 'CoLA row 1 has invalid label' in stderr
    assert 'Traceback' not in stderr
    assert not (workspace / 'benchmark.json').exists()

def test_module_benchmark_interrupt(tmp_path):
    (tmp_path / 'model.safetensors').write_bytes(b'')
    (tmp_path / 'data/cola').mkdir(parents = True)
    (tmp_path / 'data/cola/dev.tsv').write_text('toy\t1\t\tWe run.\n')
    script = '''
import runpy
import sys

from tmt.runtime import checkpoint

def interrupt(*args, **kwargs): raise KeyboardInterrupt

checkpoint.load = interrupt
sys.argv = ['tmt', 'bench', 'bench', 'model.safetensors', 'score.json', '11']
runpy.run_module('tmt', run_name = '__main__')
'''
    assert_interrupted(run_script(script, cwd = tmp_path))
    assert not (tmp_path / 'score.json').exists()
