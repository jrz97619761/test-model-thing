import base64
import json
from pathlib import Path

import pytest

INTERVALS = (100, 500, 1000, 500)
SAMPLE = ('The ', 11, 256)

# init

@pytest.mark.parametrize('args', [(), ('nested/ws', )], ids = ['cwd', 'path'])
def test_init_workspace(tmp_path, run_cli, args):
    import tmt.util.configs as configs

    code, _, stderr = run_cli('init', *args)
    assert code == 0, stderr
    root = tmp_path.joinpath(*args)
    assert json.loads((root / 'model.json').read_text()) == configs.group_config(configs.DEFAULT_CONFIG)
    assert json.loads((root / 'grid.json').read_text()) == configs.DEFAULT_GRID
    assert {path.name for path in root.iterdir()} == {'model.json', 'grid.json', 'data', 'runs'}
    assert {path.name for path in (root / 'data').iterdir()} == {'train', 'eval', 'dev', 'cola'}

@pytest.mark.parametrize(('answer', 'kept'), [('n', True), ('y', False)], ids = ['declined', 'accepted'])
def test_init_asks_before_overwriting_a_file(tmp_path, run_cli, answer, kept):
    (tmp_path / 'grid.json').write_text('existing')
    code, _, stderr = run_cli('init', input = f'{answer}\n')
    assert code == 0, stderr
    assert ((tmp_path / 'grid.json').read_text() == 'existing') == kept
    assert (tmp_path / 'model.json').is_file()
    assert (tmp_path / 'runs').is_dir()

# tokenizer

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
], ids = ['wordpiece', 'empty', 'ranks'])
def test_tokenizer_convert_rejects_invalid_source(tmp_path, run_cli, format, contents):
    (tmp_path / 'bad').write_text(contents)
    code, _, stderr = run_cli('tokenizer', 'convert', format, 'bad', 'out.json')
    assert code == 1 and 'Traceback' not in stderr
    assert not (tmp_path / 'out.json').exists()

# train

@pytest.mark.parametrize('name', ['', '.', '..', '/absolute', 'nested/name', 'nested\\name'])
def test_train_rejects_invalid_run_name(workspace, run_cli, name):
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', 'eval.bin', '--run', name)
    assert code == 1 and 'valid file or folder name' in stderr
    assert not (workspace / 'runs').exists()

@pytest.mark.parametrize(('seed', 'options', 'fragment'), [
    ('-1', (), 'seed'), (str(2**64), (), 'seed'),
    ('11', ('--sample', 'The ', '-1', '4'), 'seed'), ('11', ('--sample', 'The ', str(2**64), '4'), 'seed'),
    ('11', ('--steps', '0'), 'updates'), ('11', ('--length', '0'), 'eval generation length'),
    ('11', ('--intervals', '0', '1', '1', '1'), 'log_interval'), ('11', ('--intervals', '1', '-1', '1', '1'), 'save_interval'),
    ('11', ('--intervals', '1', '1', '0', '1'), 'eval_interval'), ('11', ('--intervals', '1', '1', '1', '0'), 'sample_interval'),
    ('11', ('--sample', 'The ', '11', '0'), 'sample_length'), ('11', ('--sample', '', '11', '4'), 'sample prompt'),
])
def test_train_invalid_values_before_model(workspace, run_cli, monkeypatch, forbid_call, seed, options, fragment):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime.model, 'Model', forbid_call)
    args = ['train', 'start', '--data', 'train.bin', 'eval.bin', '--run', 'bad', *options]
    code, _, stderr = run_cli(*args, '--', 'model.json', seed)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'runs').exists()

def test_train_start_preserves_existing_checkpoint(workspace, run_cli, monkeypatch, forbid_call):
    from tmt.runtime import runtime

    path = workspace / 'runs/named/model.safetensors'
    path.parent.mkdir(parents = True)
    path.write_bytes(b'original checkpoint')
    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', 'eval.bin', '--run', 'named')
    assert code == 1 and 'exists' in stderr
    assert path.read_bytes() == b'original checkpoint'
    assert list(path.parent.iterdir()) == [path]

@pytest.mark.parametrize('data', [('missing/*', 'eval.bin'), ('train.bin', 'missing/*')], ids = ['train', 'eval'])
def test_train_input_failure_then_retry(workspace, run_cli, data):
    args = ['train', 'start', 'model.json', '11', '--run', 'retry', '--steps', '1']
    code, _, _ = run_cli(*args, '--data', *data)
    assert code == 1
    assert not (workspace / 'runs/retry').exists()
    code, _, stderr = run_cli(*args, '--data', 'train.bin', 'eval.bin')
    assert code == 0, stderr
    root = workspace / 'runs/retry'
    assert (root / 'model.safetensors').is_file()
    manifest = json.loads((root / 'manifest/model/manifest.json').read_text())
    assert manifest['run']['status'] == 'complete'
    assert manifest['progress']['completed'] == 1

@pytest.mark.parametrize('command', [('start', 'model.json'), ('resume', 'model.safetensors')], ids = ['start', 'resume'])
def test_train_names_the_unmatched_glob(workspace, saved_model, run_cli, command):
    code, _, stderr = run_cli('train', *command, '11', '--data', 'nothing/*', 'eval.bin')
    assert code == 1 and "no files matched glob 'nothing/*'" in stderr

@pytest.fixture
def training_runs(monkeypatch):
    from tmt.runtime import runtime

    calls = []
    class Run:
        def __init__(self, *args): calls.append(args)
        def run(self): pass

    monkeypatch.setattr(runtime, 'TrainingRun', Run)
    return calls

@pytest.mark.parametrize(('extra', 'expected'), [
    (('--run', 'named'), 'runs/named/model.safetensors'),
    (('--run', 'named', '--name', 'custom'), 'runs/named/custom.safetensors'),
    ((), 'runs/fixed/model.safetensors'),
], ids = ['run', 'name', 'stamp'])
def test_train_start_dispatch(workspace, run_cli, monkeypatch, training_runs, extra, expected):
    from tmt.util import files

    monkeypatch.setattr(files, 'stamp', lambda _: 'fixed')
    code, _, stderr = run_cli('train', 'start', 'model.json', '13', '--data', 'train.bin', 'eval.bin', '--steps', '2', *extra)
    assert code == 0, stderr
    args, = training_runs
    assert args[0] == Path(expected)
    assert args[1:3] == ('train.bin', 'eval.bin')
    assert args[3] is not None and args[4] is None
    assert args[5:] == (13, 2, INTERVALS, SAMPLE, False, 8192, True)

def test_train_resume_dispatch_and_defaults(workspace, saved_model, run_cli, training_runs):
    (workspace / 'data/train').mkdir(parents = True)
    (workspace / 'data/train/a').write_bytes(b'abcd')
    code, _, stderr = run_cli('train', 'resume', 'model.safetensors', '13')
    assert code == 0, stderr
    assert training_runs == [(
        Path('model.safetensors'), 'data/train/**', 'data/eval/**', None, None,
        13, 10000, INTERVALS, SAMPLE, True, 8192, False,
    )]

# inspect

def test_inspect_checkpoint_and_manifest(workspace, saved_model, run_cli):
    from tmt.runtime.checkpoint import validate_config, load
    from tmt.util.configs import group_config

    code, stdout, stderr = run_cli('train', 'inspect', str(saved_model))
    assert code == 0, stderr
    summary = json.loads(stdout)
    assert summary['opt_step'] == 0 and summary['param_count'] > 0
    assert summary['config'] == group_config(validate_config(load(saved_model)[1]))
    assert summary['run'] is None
    manifest = workspace / 'manifest/model/manifest.json'
    manifest.parent.mkdir(parents = True)
    manifest.write_text(json.dumps({'run': {'status': 'complete'}, 'training': {'seed': 17}, 'progress': {'completed': 23}}))
    code, stdout, stderr = run_cli('train', 'inspect', str(saved_model))
    assert code == 0, stderr
    assert json.loads(stdout)['run'] == {'status': 'complete', 'seed': 17, 'completed': 23}

@pytest.mark.parametrize('record', ['{', '[]', '{}', '{"run": {}, "training": [], "progress": {}}'])
def test_inspect_rejects_invalid_manifest(workspace, saved_model, run_cli, record):
    manifest = workspace / 'manifest/model/manifest.json'
    manifest.parent.mkdir(parents = True)
    manifest.write_text(record)
    code, stdout, stderr = run_cli('train', 'inspect', str(saved_model))
    assert code == 1 and not stdout and 'Error' in stderr

def test_inspect_invalid_checkpoint(workspace, run_cli):
    (workspace / 'invalid.safetensors').write_bytes(b'invalid')
    code, stdout, stderr = run_cli('train', 'inspect', 'invalid.safetensors')
    assert code == 1 and not stdout and 'Error' in stderr

# bench

def test_bench_eval_output_and_no_target(workspace, saved_model, run_cli):
    code, _, stderr = run_cli('bench', 'eval', str(saved_model), 'score.json', '--data', 'eval.bin', '--length', '2', '--window', '1')
    assert code == 0, stderr
    score = json.loads((workspace / 'score.json').read_text())
    assert score['inputs'] == 2
    assert score['full']['targets'] == score['full']['scored_bytes'] == 1
    assert score['windows'][0]['window'] == 1
    (workspace / 'short.bin').write_bytes(b'x')
    code, _, stderr = run_cli('bench', 'eval', str(saved_model), 'missing.json', '--data', 'short.bin')
    assert code == 1 and 'byte pair' in stderr
    assert not (workspace / 'missing.json').exists()

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--length', '0'), 'eval generation length'), (('--window', '0'), 'window'),
], ids = ['length', 'window'])
def test_bench_eval_invalid_options(workspace, saved_model, run_cli, extra, fragment):
    code, _, stderr = run_cli('bench', 'eval', str(saved_model), 'score.json', '--data', 'eval.bin', *extra)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'score.json').exists()

@pytest.mark.parametrize('command', [('eval',), ('bench', '11')], ids = ['eval', 'bench'])
def test_bench_missing_output_folder_before_checkpoint_load(workspace, saved_model, run_cli, monkeypatch, forbid_call, command):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    name, *seed = command
    code, _, stderr = run_cli('bench', name, str(saved_model), 'missing/score.json', *seed)
    assert code == 1 and 'parent folder' in stderr

@pytest.mark.parametrize(('extra', 'expected'), [
    ((), ('data/cola/dev.tsv', 7, 1, 0.5)),
    (('--data', 'cola.tsv', '--epochs', '2', '--split', '0.25'), ('cola.tsv', 7, 2, 0.25)),
], ids = ['defaults', 'options'])
def test_bench_bench_dispatch_and_output(workspace, saved_model, run_cli, monkeypatch, extra, expected):
    from tmt.runtime import benchmark

    calls = []
    def score(model, cola, seed, epochs, split):
        calls.append((cola, seed, epochs, split))
        return {'bpb': {'full': {'bpb': 1}}, 'cola': []}

    monkeypatch.setattr(benchmark, 'benchmark', score)
    code, _, stderr = run_cli('bench', 'bench', str(saved_model), 'score.json', '7', *extra)
    assert code == 0, stderr
    assert calls == [expected]
    assert json.loads((workspace / 'score.json').read_text()) == {'bpb': {'full': {'bpb': 1}}, 'cola': []}

def test_bench_bench_invalid_epochs_leaves_no_output(workspace, saved_model, run_cli):
    code, _, stderr = run_cli('bench', 'bench', str(saved_model), 'score.json', '11', '--epochs', '0')
    assert code == 1 and 'epochs' in stderr
    assert not (workspace / 'score.json').exists()

# generate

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

@pytest.mark.parametrize(('command', 'rest'), [
    (('generate', ), ('out', 'x')), (('bench', 'bench'), ('out', )),
], ids = ['generate', 'bench'])
@pytest.mark.parametrize('seed', ['-1', str(2**64)])
def test_seed_rejected_before_checkpoint_load(workspace, saved_model, run_cli, monkeypatch, forbid_call, command, rest, seed):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    code, _, stderr = run_cli(*command, '--', str(saved_model), *rest, seed)
    assert code == 1 and 'seed' in stderr
    assert not (workspace / 'out').exists()

# sweep

@pytest.mark.parametrize(('extra', 'expected'), [
    ((), (('data/train/**', 'data/eval/**', 'data/dev/**'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
    ((
        '--data', 'train.bin', 'eval.bin', 'dev.bin', '--name', 'candidate', '--steps', '3', '--length', '9',
        '--intervals', '2', '3', '4', '5', '--sample', 'abc', '8', '6',
    ), (('train.bin', 'eval.bin', 'dev.bin'), 'candidate', 3, (2, 3, 4, 5), ('abc', 8, 6), 9)),
], ids = ['defaults', 'options'])
def test_sweep_dispatch(workspace, run_cli, monkeypatch, extra, expected):
    from tmt.runtime import runtime

    calls = []
    monkeypatch.setattr(runtime, 'sweep', lambda *args: calls.append(args))
    code, _, stderr = run_cli('sweep', 'grid.json', 'model.json', 'results', '7', *extra)
    assert code == 0, stderr
    data, name, steps, intervals, sample, length = expected
    assert calls == [(
        *data, Path('grid.json'), Path('model.json'), Path('results'),
        name, 7, steps, intervals, sample, length,
    )]
