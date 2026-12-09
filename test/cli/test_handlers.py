import base64
import json
from pathlib import Path

import pytest

def test_init_templates(tmp_path, run_cli):
    import tmt.util.configs as configs

    code, _, stderr = run_cli('init')
    assert code == 0, stderr
    model = json.loads((tmp_path / 'model.json').read_text())
    assert model == configs.group_config(configs.DEFAULT_CONFIG)
    assert set(model) == {'core', 'hparams', 'custom'}
    assert json.loads((tmp_path / 'grid.json').read_text()) == configs.DEFAULT_GRID
    manifest = json.loads((tmp_path / 'run.example.json').read_text())
    assert manifest['model'] == model
    assert manifest['training']['seed'] == 11
    assert manifest['progress']['completed'] == 0
    assert {p.name for p in tmp_path.glob('*.json')} == {'model.json', 'grid.json', 'run.example.json'}
    for directory in ('data/train', 'data/eval', 'data/dev', 'runs'):
        assert (tmp_path / directory).is_dir()

    code, _, stderr = run_cli('init', '--output', 'custom/model.json')
    assert code == 0, stderr
    assert json.loads((tmp_path / 'custom/model.json').read_text()) == model
    assert list((tmp_path / 'custom').iterdir()) == [tmp_path / 'custom/model.json']

@pytest.mark.parametrize('args', [('init',), ('init', '--output', 'model.json')])
def test_init_preserves_existing_files(tmp_path, run_cli, args):
    (tmp_path / 'model.json').write_bytes(b'existing')
    code, _, stderr = run_cli(*args)
    assert code == 1
    assert 'exist' in stderr.lower()
    assert (tmp_path / 'model.json').read_bytes() == b'existing'
    assert set(tmp_path.iterdir()) == {tmp_path / 'model.json'}

def test_init_conflict_after_first_template_preserves_conflicting_file(tmp_path, run_cli):
    (tmp_path / 'grid.json').write_bytes(b'existing')
    code, _, _ = run_cli('init')
    assert code == 1
    assert (tmp_path / 'grid.json').read_bytes() == b'existing'
    assert (tmp_path / 'model.json').is_file()
    assert not (tmp_path / 'run.example.json').exists()

@pytest.mark.parametrize('format', ['huggingface', 'tiktoken'])
def test_tokenizer_convert_and_overwrite_prompt(tmp_path, run_cli, format):
    source = tmp_path / 'source'
    if format == 'huggingface':
        source.write_text(json.dumps({'model': {'type': 'BPE', 'merges': ['a b']}}))
    else:
        rows = [(bytes([i]), i) for i in range(256)] + [(b'ab', 256)]
        source.write_text(''.join(f'{base64.b64encode(token).decode()} {rank}\n' for token, rank in rows))
    args = ('tokenizer', 'convert', format, str(source), 'merges.json')
    code, _, stderr = run_cli(*args)
    assert code == 0, stderr
    output = tmp_path / 'merges.json'
    assert json.loads(output.read_text()) == {'merges': [[97, 98]]}
    output.write_text('kept')
    code, _, stderr = run_cli(*args, input = 'n\n')
    assert code == 1 and 'converted' not in stderr.lower()
    assert output.read_text() == 'kept'
    code, _, stderr = run_cli(*args, input = 'y\n')
    assert code == 0 and 'converted' in stderr.lower()
    assert json.loads(output.read_text()) == {'merges': [[97, 98]]}

@pytest.mark.parametrize(('format', 'contents'), [
    ('huggingface', '{"model": {"type": "WordPiece", "merges": ["a b"]}}'),
    ('huggingface', '{"model": {"type": "BPE", "merges": []}}'),
    ('tiktoken', 'not valid ranks'),
])
def test_tokenizer_convert_rejects_invalid_source(tmp_path, run_cli, format, contents):
    (tmp_path / 'bad').write_text(contents)
    code, _, _ = run_cli('tokenizer-convert', format, 'bad', 'out.json')
    assert code in (1, 2)
    assert not (tmp_path / 'out.json').exists()

@pytest.mark.parametrize('args', [
    ('model.safetensors', '--run', 'name'),
    ('--resume',),
    ('--resume', '--run', 'name'),
    ('model.safetensors', '--resume', '--config', 'model.json'),
    ('model.safetensors', '--resume', '--bpe', 'merges.json'),
])
def test_train_argument_conflicts(workspace, run_cli, args):
    before = {p: p.read_bytes() for p in workspace.rglob('*') if p.is_file()}
    code, _, _ = run_cli('train', '--seed', '11', *args)
    assert code == 2
    assert {p: p.read_bytes() for p in workspace.rglob('*') if p.is_file()} == before

@pytest.mark.parametrize('name', ['', '.', '..', '/absolute', 'nested/name', 'nested\\name'])
def test_train_rejects_invalid_run_name(workspace, run_cli, name):
    code, _, stderr = run_cli('train', '--seed', '11', '--data', 'train.bin', '--run', name)
    assert code == 1 and 'valid file or folder name' in stderr
    assert not (workspace / 'runs').exists()

@pytest.mark.parametrize(('option', 'value', 'fragment'), [
    ('--seed', '-1', 'seed'), ('--seed', str(2**64), 'seed'),
    ('--sample-seed', '-1', 'seed'), ('--sample-seed', str(2**64), 'seed'),
    ('--updates', '0', 'updates'), ('--max-bytes', '0', 'max bytes'),
    ('--log-interval', '0', 'log_interval'), ('--save-interval', '-1', 'save_interval'),
    ('--eval-interval', '0', 'eval_interval'), ('--sample-interval', '0', 'sample_interval'),
    ('--sample-length', '0', 'sample_length'), ('--sample-prompt', '', 'sample prompt'),
])
def test_train_invalid_values_before_model(workspace, run_cli, monkeypatch, forbid_call, option, value, fragment):
    from tmt.runtime import runtime
    monkeypatch.setattr(runtime.model, 'Model', forbid_call)
    args = ['train', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'bad', '--seed', '11']
    code, _, stderr = run_cli(*args, option, value)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'runs').exists()

def test_fresh_train_preserves_existing_checkpoint(workspace, run_cli, monkeypatch, forbid_call):
    from tmt.cli import handlers
    path = workspace / 'existing.safetensors'
    path.write_bytes(b'original checkpoint')
    monkeypatch.setattr(handlers.runtime, 'TrainingRun', forbid_call)
    code, _, stderr = run_cli('train', str(path), '--data', 'train.bin', '--seed', '11')
    assert code == 1 and 'exists' in stderr
    assert path.read_bytes() == b'original checkpoint'
    assert not (workspace / 'manifest').exists()

@pytest.mark.parametrize('which', ['train', 'eval'])
def test_train_input_failure_then_retry(workspace, run_cli, which):
    args = ['train', '--seed', '11', '--run', 'retry', '--updates', '1', '--data', 'train.bin', '--eval-data', 'eval.bin']
    option = '--data' if which == 'train' else '--eval-data'
    code, _, _ = run_cli(*args, option, 'missing/*')
    assert code == 1
    assert not (workspace / 'runs/retry').exists()
    code, _, stderr = run_cli(*args)
    assert code == 0, stderr
    root = workspace / 'runs/retry'
    assert (root / 'model.safetensors').is_file()
    manifest = json.loads((root / 'manifest/model/manifest.json').read_text())
    assert manifest['run']['status'] == 'complete'
    assert manifest['progress']['completed'] == 1

@pytest.mark.parametrize(('extra', 'expected', 'new'), [
    (('--run', 'named'), Path('runs/named/model.safetensors'), True),
    (('--run', 'named', '--name', 'custom'), Path('runs/named/custom.safetensors'), True),
    (('explicit.safetensors',), 'explicit.safetensors', False),
    ((), Path('runs/fixed/model.safetensors'), True),
])
def test_train_dispatch_paths(workspace, run_cli, monkeypatch, extra, expected, new):
    from tmt.cli import handlers
    calls = []
    class Run:
        def __init__(self, *args): calls.append(args)
        def run(self): pass
    monkeypatch.setattr(handlers.runtime, 'TrainingRun', Run)
    monkeypatch.setattr(handlers.files, 'stamp', lambda _: 'fixed')
    code, _, stderr = run_cli('train', '--seed', '13', '--data', 'train.bin', '--eval-data', 'eval.bin', '--updates', '2', *extra)
    assert code == 0, stderr
    args, = calls
    assert args[0] == expected
    assert args[1:3] == ('train.bin', 'eval.bin')
    assert args[3] is not None and args[4] is None
    assert args[5:7] == (13, 2)
    assert args[-3:] == (False, 8192, new)

def test_inspect_checkpoint_and_manifest(workspace, saved_model, run_cli):
    from tmt.runtime.checkpoint import validate_config, load
    from tmt.util.configs import group_config
    
    code, stdout, stderr = run_cli('inspect', str(saved_model))
    assert code == 0, stderr
    summary = json.loads(stdout)
    assert summary['opt_step'] == 0 and summary['param_count'] > 0
    assert summary['config'] == group_config(validate_config(load(saved_model)[1]))
    assert summary['run'] is None
    manifest = workspace / 'manifest/model/manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'run': {'status': 'complete'}, 'training': {'seed': 17}, 'progress': {'completed': 23}}))
    code, stdout, stderr = run_cli('inspect', str(saved_model))
    assert code == 0, stderr
    assert json.loads(stdout)['run'] == {'status': 'complete', 'seed': 17, 'completed': 23}

@pytest.mark.parametrize('record', ['{', '[]', '{}', '{"run": {}, "training": [], "progress": {}}'])
def test_inspect_rejects_invalid_manifest(workspace, saved_model, run_cli, record):
    manifest = workspace / 'manifest/model/manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(record)
    code, stdout, stderr = run_cli('inspect', str(saved_model))
    assert code == 1 and not stdout and 'error' in stderr

def test_inspect_invalid_checkpoint(workspace, run_cli):
    (workspace / 'invalid.safetensors').write_bytes(b'invalid')
    code, stdout, stderr = run_cli('inspect', 'invalid.safetensors')
    assert code == 1 and not stdout and 'error' in stderr

def test_evaluate_output_and_no_target(workspace, saved_model, run_cli):
    code, _, stderr = run_cli('evaluate', str(saved_model), 'score.json', '--data', 'eval.bin', '--max-bytes', '2', '--windows', '1')
    assert code == 0, stderr
    score = json.loads((workspace / 'score.json').read_text())
    assert score['inputs'] == 2
    assert score['full']['targets'] == score['full']['scored_bytes'] == 1
    assert score['windows'][0]['window'] == 1
    (workspace / 'short.bin').write_bytes(b'x')
    code, _, stderr = run_cli('evaluate', str(saved_model), 'missing.json', '--data', 'short.bin')
    assert code == 1 and 'byte pair' in stderr
    assert not (workspace / 'missing.json').exists()

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--max-bytes', '0'), 'max bytes'), (('--windows', '0'), 'window'),
])
def test_evaluate_invalid_options(workspace, saved_model, run_cli, extra, fragment):
    code, _, stderr = run_cli('evaluate', str(saved_model), 'score.json', '--data', 'eval.bin', *extra)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'score.json').exists()

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--length=-1',), 'negative generation'), (('--temp=nan',), 'temperature'),
    (('--temp=inf',), 'temperature'), (('--temp=-inf',), 'temperature'),
])
def test_generate_invalid_options(workspace, saved_model, run_cli, extra, fragment):
    code, _, stderr = run_cli('generate', str(saved_model), 'out.bin', 'prompt', '11', *extra)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'out.bin').exists()

@pytest.mark.parametrize(('extra', 'length', 'temp'), [
    ((), 512, -1.0), (('--length', '3', '--temp', '0.75'), 3, 0.75),
], ids = ['defaults', 'options'])
def test_generate_dispatch(workspace, saved_model, run_cli, monkeypatch, extra, length, temp):
    from tmt.runtime import runtime

    calls = []
    def generate(model, prompt, steps, seed, temp):
        calls.append((prompt, steps, seed, temp))
        return b'out'

    monkeypatch.setattr(runtime, 'generate', generate)
    code, _, stderr = run_cli('generate', str(saved_model), 'out.bin', 'prompt', '11', *extra)
    assert code == 0, stderr
    assert calls == [('prompt', length, 11, temp)]
    assert (workspace / 'out.bin').read_bytes() == b'out'

@pytest.mark.parametrize(('extra', 'limit'), [((), 512), (('--length', '3'), 3), (('--length', '0'), 0)], ids = ['default', 'length', 'zero'])
def test_generate_output(workspace, saved_model, run_cli, extra, limit):
    code, _, stderr = run_cli('generate', str(saved_model), 'out.bin', 'prompt', '11', *extra)
    assert code == 0, stderr
    assert len((workspace / 'out.bin').read_bytes()) <= limit

def test_generate_validation(workspace, saved_model, run_cli):
    code, _, stderr = run_cli('generate', str(saved_model), 'empty.bin', '', '11')
    assert code == 1 and 'prompt' in stderr
    assert not (workspace / 'empty.bin').exists()
    code, _, stderr = run_cli('generate', str(saved_model), 'missing/out.bin', 'x', '11')
    assert code == 1 and 'parent folder' in stderr

@pytest.mark.parametrize('command', [('eval',), ('bench', '11')], ids = ['eval', 'bench'])
def test_bench_missing_output_folder_before_checkpoint_load(workspace, saved_model, run_cli, monkeypatch, forbid_call, command):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    name, *seed = command
    code, _, stderr = run_cli('bench', name, str(saved_model), 'missing/score.json', *seed)
    assert code == 1 and 'parent folder' in stderr

@pytest.mark.parametrize('command', [('start', 'model.json'), ('resume', 'model.safetensors')], ids = ['start', 'resume'])
def test_train_names_the_unmatched_glob(workspace, saved_model, run_cli, command):
    code, _, stderr = run_cli('train', *command, '11', '--data', 'nothing/*', 'eval.bin')
    assert code == 1 and "no files matched glob 'nothing/*'" in stderr

@pytest.mark.parametrize('command', ['generate', 'benchmark'])
@pytest.mark.parametrize('seed', ['-1', str(2**64)])
def test_seed_rejected_before_checkpoint_load(workspace, run_cli, monkeypatch, forbid_call, command, seed):
    from tmt.cli import handlers
    monkeypatch.setattr(handlers.checkpoint, 'load', forbid_call)
    args = (command, 'missing.safetensors', 'out', 'x') if command == 'generate' else (command, 'missing.safetensors', 'out')
    code, _, stderr = run_cli(*args, '--seed', seed)
    assert code == 1 and 'seed' in stderr
    assert not (workspace / 'out').exists()

def test_benchmark_dispatch_and_output(workspace, saved_model, run_cli, monkeypatch):
    from tmt.cli import handlers
    calls = []
    def benchmark(model, cola, seed, epochs, split):
        calls.append((cola, seed, epochs, split))
        return {'bpb': {'full': {'bpb': 1}}, 'cola': []}
    monkeypatch.setattr(handlers.benchmark, 'benchmark', benchmark)
    code, _, stderr = run_cli('benchmark', str(saved_model), 'score.json', '--cola-data', 'cola.tsv', '--seed', '7', '--epochs', '2', '--split', '0.25')
    assert code == 0, stderr
    assert calls == [('cola.tsv', 7, 2, 0.25)]
    assert json.loads((workspace / 'score.json').read_text()) == {'bpb': {'full': {'bpb': 1}}, 'cola': []}

def test_benchmark_invalid_epochs_leaves_no_output(workspace, saved_model, run_cli):
    code, _, stderr = run_cli('benchmark', str(saved_model), 'score.json', '--seed', '11', '--epochs', '0')
    assert code == 1 and 'epochs' in stderr
    assert not (workspace / 'score.json').exists()

def test_sweep_argument_dispatch(workspace, run_cli, monkeypatch):
    from tmt.cli import handlers
    calls = []
    monkeypatch.setattr(handlers.runtime, 'sweep', lambda *args: calls.append(args))
    code, _, stderr = run_cli(
        'sweep', 'grid.json', 'results', '--data', 'train.bin', '--eval-data', 'eval.bin',
        '--dev-data', 'dev.bin', '--config', 'model.json', '--name', 'candidate',
        '--seed', '7', '--updates', '3', '--max-bytes', '9', '--log-interval', '2',
        '--save-interval', '3', '--eval-interval', '4', '--sample-interval', '5',
        '--sample-prompt', 'abc', '--sample-seed', '8', '--sample-length', '6',
    )
    assert code == 0, stderr
    assert calls == [(
        'train.bin', 'eval.bin', 'dev.bin', 'grid.json', 'model.json', 'results',
        'candidate', 7, 3, (2, 3, 4, 5), ('abc', 8, 6), 9,
    )]
