import json
import signal
import subprocess
import sys

import pytest

from tmt.runtime import benchmark, checkpoint


@pytest.mark.parametrize('use_bpe', [False, True], ids = ['byte', 'bpe'])
def test_train_resume_workflow(workspace, run_cli, use_bpe):
    document = b'ABABC'
    (workspace / 'train.bin').write_bytes(document)
    (workspace / 'eval.bin').write_bytes(document)
    data = ('--data', 'train.bin', '--eval-data', 'eval.bin')
    options = ('--seed', '11', '--updates', '2', *data)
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

    run('train', '--run', 'tiny', *options, *bpe)
    saved = workspace / 'runs/tiny/model.safetensors'
    assert json.loads(run('inspect', str(saved)))['opt_step'] == 2

    if use_bpe:
        tokenizer.unlink()
        code, _, stderr = run_cli('train', str(saved), '--resume', *options, *bpe)
        assert code == 2
        assert '--bpe cannot be used with --resume' in stderr

    run('train', str(saved), '--resume', *options)
    info = json.loads(run('inspect', str(saved)))
    assert info['opt_step'] == 4
    assert info['run'] == {'status': 'complete', 'seed': 11, 'completed': 2}
    loaded, _ = checkpoint.load(saved)
    assert loaded.tokenizer.mergelist() == merges
    if use_bpe: assert loaded.tokenizer.encode(document) == [257, 257, 67]

    run('evaluate', str(saved), 'eval.json', '--data', 'eval.bin', '--windows', '1', '2')
    score = json.loads((workspace / 'eval.json').read_text())
    assert score['full']['scored_bytes'] == (3 if use_bpe else 4)
    assert [row['window'] for row in score['windows']] == [1, 2]

    run('generate', str(saved), 'sample.bin', 'AB', '--seed', '11', '--steps', '3', '--temperature', '0.75')
    assert len((workspace / 'sample.bin').read_bytes()) <= 3


def test_benchmark_workflow(workspace, run_cli, monkeypatch, model_init):
    saved = workspace / 'model.safetensors'
    model = model_init()
    checkpoint.save(saved, model, model.config, None)
    (workspace / 'cola.tsv').write_text('toy\t1\t\tWe run.\ntoy\t0\t\tRuns we.\n')
    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'ABC', ))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, ))

    code, _, stderr = run_cli('benchmark', str(saved), 'benchmark.json', '--seed', '11', '--cola-data', 'cola.tsv')
    assert code == 0, stderr
    result = json.loads((workspace / 'benchmark.json').read_text())
    assert result['bpb']['full']['scored_bytes'] == 2
    epoch, = result['cola']
    assert epoch['epoch'] == 1
    for part in ('train', 'held'):
        assert sum(epoch[part][name] for name in ('tp', 'tn', 'fp', 'fn')) == 1


def test_module_help(tmp_path):
    result = subprocess.run(
        [sys.executable, '-m', 'tmt', 'help', 'train'], cwd = tmp_path,
        capture_output = True, text = True, timeout = 20
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith('## train\n')
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('name', ['SIGINT', 'SIGTERM'])
@pytest.mark.parametrize('entry', ['module', 'main'])
def test_train_signal_saves_checkpoint(workspace, name, entry, model_init, model_snapshot):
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
    result = subprocess.run(
        [sys.executable, '-c', script, name, entry, 'train',
         '--data', 'train.bin', '--eval-data', 'eval.bin',
         '--run', 'interrupted', '--seed', '11', '--updates', '3'],
        cwd = workspace, capture_output = True, text = True, timeout = 20
    )
    assert result.returncode == -signal.SIGINT, result.stderr
    assert result.stderr.splitlines().count('tmt: interrupted') == 1
    assert 'Traceback' not in result.stderr

    run = workspace / 'runs/interrupted'
    record = json.loads((run / 'manifest/model/manifest.json').read_text())
    assert record['run']['status'] == 'interrupted'
    assert record['progress'] == {'completed': 1, 'opt': {'initial': 0, 'current': 1}}
    loaded, _ = checkpoint.load(run / 'model.safetensors')
    expected = model_init()
    expected.train_step((65, 66, False))
    assert model_snapshot(loaded) == model_snapshot(expected)


def test_benchmark_rejects_bad_cola_without_output(workspace, run_cli, monkeypatch, model_init):
    saved = workspace / 'model.safetensors'
    model = model_init()
    checkpoint.save(saved, model, model.config, None)
    (workspace / 'bad.tsv').write_text('toy\t2\t\tWe run.\n')
    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'ABC', ))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, ))

    code, _, stderr = run_cli('benchmark', str(saved), 'benchmark.json', '--seed', '11', '--cola-data', 'bad.tsv')
    assert code == 1
    assert 'CoLA row 1 has invalid label' in stderr
    assert 'Traceback' not in stderr
    assert not (workspace / 'benchmark.json').exists()


def test_module_benchmark_interrupt(tmp_path):
    script = '''
import runpy
import sys

from tmt.runtime import checkpoint

def interrupt(*args, **kwargs): raise KeyboardInterrupt

checkpoint.load = interrupt
sys.argv = ['tmt', 'benchmark', 'model.safetensors', 'score.json', '--seed', '11']
runpy.run_module('tmt', run_name = '__main__')
'''
    result = subprocess.run(
        [sys.executable, '-c', script], cwd = tmp_path,
        capture_output = True, text = True, timeout = 20
    )
    assert result.returncode == -signal.SIGINT, result.stderr
    assert result.stderr.splitlines().count('tmt: interrupted') == 1
    assert 'Traceback' not in result.stderr
    assert not (tmp_path / 'score.json').exists()
