import base64
import json
from pathlib import Path

import pytest

INTERVALS = (100, 500, 1000, 500)
SAMPLE = ('The ', 11, 256)
LONG = 'long' * 30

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

@pytest.mark.parametrize(('flags', 'answer', 'kept'), [
    ((), 'y', True), (('--wipe', ), 'n', True), (('--wipe', ), 'y', False),
], ids = ['default', 'wipe-declined', 'wipe-accepted'])
def test_init_wipes_folders_only_with_flag(tmp_path, run_cli, flags, answer, kept):
    code, _, stderr = run_cli('init')
    assert code == 0, stderr
    saved = [tmp_path / 'runs/old/model.safetensors', tmp_path / 'data/train/doc.bin']
    saved[0].parent.mkdir()
    for path in saved: path.write_bytes(b'saved')

    # 2 file prompts, then with --wipe 1 prompt each for runs and the 4 data folders
    code, stdout, stderr = run_cli('init', *flags, input = f'{answer}\n' * 7)
    assert code == 0, stderr
    assert [path.exists() for path in saved] == [kept, kept]
    assert (stdout + stderr).count('Wipe directory') == (5 if flags else 0)
    assert (tmp_path / 'runs').is_dir()
    assert {path.name for path in (tmp_path / 'data').iterdir()} == {'train', 'eval', 'dev', 'cola'}

def test_init_wipe_skips_symlinked_folder(tmp_path, run_cli):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'kept.bin').write_bytes(b'kept')
    (tmp_path / 'ws').mkdir()
    link = tmp_path / 'ws/runs'
    link.symlink_to(outside, target_is_directory = True)

    code, _, stderr = run_cli('init', 'ws', '--wipe', input = 'y\n' * 7)
    assert code == 0, stderr
    assert f'Not wiping {(tmp_path / "ws").resolve() / "runs"}: it is a symlink.' in stderr
    assert 'Wipe directory' not in stderr
    assert link.is_symlink() and link.resolve() == outside.resolve()
    assert (outside / 'kept.bin').read_bytes() == b'kept'

@pytest.mark.parametrize('path', ['exp[draft]', 'tag[/b]'], ids = ['tag', 'closing'])
def test_init_prints_path_as_text(tmp_path, run_cli, path):
    code, _, stderr = run_cli('init', path)
    assert code == 0, stderr
    # Rich wraps lines that are wider than the console
    assert str((tmp_path / path).resolve()) in stderr.replace('\n', '')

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

@pytest.mark.parametrize(('format', 'contents', 'fragment'), [
    ('huggingface', b'{"model": {"type": "WordPiece", "merges": ["a b"]}}', 'type BPE'),
    ('huggingface', b'{"model": {"type": "BPE", "merges": []}}', 'no merges'),
    ('tiktoken', b'not valid ranks', 'invalid tiktoken'),
    ('tiktoken', b'\xff\xfe 0\n', "'bad' is not UTF-8"),
], ids = ['wordpiece', 'empty', 'ranks', 'binary'])
def test_tokenizer_convert_rejects_invalid_source(tmp_path, run_cli, format, contents, fragment):
    (tmp_path / 'bad').write_bytes(contents)
    code, _, stderr = run_cli('tokenizer', 'convert', format, 'bad', 'out.json')
    assert code == 1 and fragment in stderr and 'Traceback' not in stderr
    assert not (tmp_path / 'out.json').exists()

# train

@pytest.mark.parametrize('option', ['--run', '--name'])
@pytest.mark.parametrize('name', ['', '.', '..', '../x', '/absolute', 'nested/name', 'nested\\name'])
def test_train_rejects_invalid_run_name(workspace, run_cli, option, name):
    before = set(workspace.iterdir())
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', option, name)
    assert code == 1 and 'valid file or folder name' in stderr
    assert set(workspace.iterdir()) == before

@pytest.mark.parametrize(('seed', 'options', 'fragment'), [
    ('-1', (), "'seed'"), (str(2**64), (), "'seed'"),
    ('11', ('--sample', 'The ', '-1', '4'), '--sample SEED'), ('11', ('--sample', 'The ', str(2**64), '4'), '--sample SEED'),
    ('11', ('--steps', '0'), '--steps'), ('11', ('--length', '0'), '--length'),
    ('11', ('--intervals', '0', '1', '1', '1'), '--intervals LOG'), ('11', ('--intervals', '1', '-1', '1', '1'), '--intervals SAVE'),
    ('11', ('--intervals', '1', '1', '0', '1'), '--intervals EVAL'), ('11', ('--intervals', '1', '1', '1', '0'), '--intervals SAMPLE'),
    ('11', ('--sample', 'The ', '11', '0'), '--sample LENGTH'), ('11', ('--sample', '', '11', '4'), '--sample PROMPT'),
])
def test_train_invalid_values_before_model(workspace, run_cli, monkeypatch, forbid_call, seed, options, fragment):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime.model, 'Model', forbid_call)
    args = ['train', 'start', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'bad', *options]
    code, _, stderr = run_cli(*args, '--', 'model.json', seed)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'runs').exists()

def test_train_start_preserves_existing_checkpoint(workspace, run_cli, monkeypatch, forbid_call):
    from tmt.runtime import runtime

    path = workspace / 'runs/named/model.safetensors'
    path.parent.mkdir(parents = True)
    path.write_bytes(b'original checkpoint')
    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'named')
    assert code == 1 and 'exists' in stderr
    assert path.read_bytes() == b'original checkpoint'
    assert list(path.parent.iterdir()) == [path]

@pytest.mark.parametrize('contents', ['[]', '"merges"', 'null'], ids = ['list', 'string', 'null'])
def test_train_rejects_non_object_bpe(workspace, run_cli, monkeypatch, forbid_call, contents):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    (workspace / 'bpe.json').write_text(contents)
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--bpe', 'bpe.json')
    assert code == 1 and 'should be of type dict' in stderr and 'Traceback' not in stderr
    assert not (workspace / 'runs').exists()

@pytest.mark.parametrize('data', [
    ('--data', 'missing/*', '--eval-data', 'eval.bin'), ('--data', 'train.bin', '--eval-data', 'missing/*'),
], ids = ['train', 'eval'])
def test_train_input_failure_then_retry(workspace, run_cli, data):
    args = ['train', 'start', 'model.json', '11', '--run', 'retry', '--steps', '1']
    code, _, _ = run_cli(*args, *data)
    assert code == 1
    assert not (workspace / 'runs/retry').exists()
    code, _, stderr = run_cli(*args, '--data', 'train.bin', '--eval-data', 'eval.bin')
    assert code == 0, stderr
    root = workspace / 'runs/retry'
    assert (root / 'model.safetensors').is_file()
    manifest = json.loads((root / 'manifest/model/manifest.json').read_text())
    assert manifest['run']['status'] == 'complete'
    assert manifest['progress']['completed'] == 1

@pytest.mark.parametrize('command', [('start', 'model.json'), ('resume', 'model.safetensors')], ids = ['start', 'resume'])
@pytest.mark.parametrize(('data', 'role', 'pattern'), [
    (('--data', 'nothing/*', '--eval-data', 'eval.bin'), 'train', 'nothing/*'),
    (('--data', 'train.bin', '--eval-data', 'nothing/*'), 'eval', 'nothing/*'),
], ids = ['train', 'eval'])
def test_train_names_the_unmatched_glob(workspace, saved_model, run_cli, monkeypatch, forbid_call, command, data, role, pattern):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    code, _, stderr = run_cli('train', *command, '11', *data)
    assert code == 1 and f'no files matched {role} glob {pattern!r}' in stderr

@pytest.mark.parametrize(('command', 'filled', 'role'), [
    (('train', 'start', 'model.json', '11'), (), 'train'),
    (('train', 'start', 'model.json', '11'), ('train', ), 'eval'),
    (('train', 'resume', 'model.safetensors', '11'), (), 'train'),
    (('train', 'resume', 'model.safetensors', '11'), ('train', ), 'eval'),
    (('bench', 'eval', 'model.safetensors', 'score.json'), (), 'eval'),
    (('sweep', 'grid.json', 'model.json', 'out', '11'), (), 'train'),
    (('sweep', 'grid.json', 'model.json', 'out', '11'), ('train', ), 'eval'),
    (('sweep', 'grid.json', 'model.json', 'out', '11'), ('train', 'eval'), 'dev'),
], ids = ['start-train', 'start-eval', 'resume-train', 'resume-eval', 'bench', 'sweep-train', 'sweep-eval', 'sweep-dev'])
def test_fresh_workspace_names_the_empty_glob(tmp_path, run_cli, monkeypatch, forbid_call, command, filled, role):
    from tmt.runtime import checkpoint

    code, _, stderr = run_cli('init')
    assert code == 0, stderr
    (tmp_path / 'model.safetensors').write_bytes(b'not loaded')
    for folder in filled: (tmp_path / 'data' / folder / 'doc.bin').write_bytes(b'abcd')

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    before = sorted(tmp_path.rglob('*'))
    code, _, stderr = run_cli(*command)
    assert code == 1 and f"no files matched {role} glob 'data/{role}/**'" in stderr
    assert sorted(tmp_path.rglob('*')) == before

@pytest.mark.parametrize(('command', 'data', 'role'), [
    (('train', 'start', 'model.json', '11'), ('--data', 'empty/**', '--eval-data', 'eval.bin'), 'train'),
    (('train', 'start', 'model.json', '11'), ('--data', 'train.bin', '--eval-data', 'empty/**'), 'eval'),
    (('sweep', 'grid.json', 'model.json', 'out', '11'), ('--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'empty/**'), 'dev'),
], ids = ['start-train', 'start-eval', 'sweep-dev'])
def test_glob_of_empty_files_rejected(workspace, run_cli, monkeypatch, forbid_call, command, data, role):
    from tmt.runtime import runtime

    (workspace / 'empty').mkdir()
    for name in ('a.bin', 'b.bin'): (workspace / 'empty' / name).write_bytes(b'')
    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    monkeypatch.setattr(runtime, 'sweep', forbid_call)
    before = sorted(workspace.rglob('*'))
    code, _, stderr = run_cli(*command, *data)
    assert code == 1 and f"{role} glob 'empty/**' matched only empty files" in stderr
    assert sorted(workspace.rglob('*')) == before

@pytest.mark.parametrize(('eval_data', 'extra', 'fragment'), [
    (b'efgh', ('--length', '1'), "byte pair (eval glob 'eval.bin', byte budget 1)"),
    (b'AB', ('--length', '2', '--bpe', 'bpe.json'), "eval glob 'eval.bin' has no next-token target within the byte budget 2"),
], ids = ['byte', 'bpe'])
def test_train_eval_budget_without_target_before_run_folder(workspace, run_cli, monkeypatch, forbid_call, eval_data, extra, fragment):
    from tmt.runtime import runtime

    (workspace / 'eval.bin').write_bytes(eval_data)
    (workspace / 'bpe.json').write_text(json.dumps({'merges': [[65, 66]]}))
    monkeypatch.setattr(runtime.model.Model, 'train_step', forbid_call)
    code, _, stderr = run_cli('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'short', *extra)
    # the error box wraps long messages
    assert code == 1 and fragment in ' '.join(stderr.replace('│', '').split())
    assert not (workspace / 'runs').exists()

@pytest.fixture
def training_runs(monkeypatch):
    from tmt.runtime import runtime

    calls = []
    class Run:
        def __init__(self, *args, **kwargs): calls.append((args, kwargs))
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
    code, _, stderr = run_cli('train', 'start', 'model.json', '13', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2', *extra)
    assert code == 0, stderr
    (args, kwargs), = training_runs
    assert args[0] == Path(expected)
    assert args[1:3] == ('train.bin', 'eval.bin')
    assert args[3] is not None and args[4] is None
    assert args[5:] == (13, 2, INTERVALS, SAMPLE)
    assert kwargs == {'resume': False, 'max_bytes': 8192}

@pytest.mark.parametrize(('command', 'saved'), [
    (('init', LONG), LONG),
    (('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', LONG), f'runs/{LONG}/model.safetensors'),
], ids = ['init', 'train'])
def test_success_line_keeps_long_path_on_one_line(workspace, run_cli, training_runs, command, saved):
    code, _, stderr = run_cli(*command)
    assert code == 0, stderr
    # stderr is not a terminal here, so a wrapped path would break across lines
    assert str((workspace / saved).resolve()) in stderr

@pytest.mark.parametrize(('extra', 'data'), [
    ((), ('data/train/**', 'data/eval/**')),
    (('--data', 'train.bin'), ('train.bin', 'data/eval/**')),
    (('--eval-data', 'eval.bin'), ('data/train/**', 'eval.bin')),
], ids = ['defaults', 'train', 'eval'])
def test_train_resume_dispatch_and_defaults(workspace, saved_model, run_cli, training_runs, extra, data):
    for folder in ('train', 'eval'):
        (workspace / 'data' / folder).mkdir(parents = True)
        (workspace / 'data' / folder / 'a').write_bytes(b'abcd')

    code, _, stderr = run_cli('train', 'resume', 'model.safetensors', '13', *extra)
    assert code == 0, stderr
    assert training_runs == [(
        (Path('model.safetensors'), *data, None, None, 13, 10000, INTERVALS, SAMPLE),
        {'resume': True, 'max_bytes': 8192},
    )]

@pytest.mark.parametrize(('module', 'listed', 'other'), [
    ('block', 'BLOCKS', 'LOSSES'), ('loss', 'LOSSES', 'BLOCKS'),
], ids = ['block', 'loss'])
def test_train_list(run_cli, monkeypatch, module, listed, other):
    from tmt.model import blocks

    monkeypatch.setitem(getattr(blocks, listed), 'probe[x]', (object, 'Listed [here].'))
    monkeypatch.setitem(getattr(blocks, other), 'unlisted', (object, 'Other registry.'))
    code, stdout, stderr = run_cli('train', 'list', module)
    assert code == 0, stderr
    registry = getattr(blocks, listed)
    assert stdout.splitlines() == [f'{name}: {desc}' for name, (_, desc) in registry.items()]
    assert stdout.splitlines()[-1] == 'probe[x]: Listed [here].'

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
    (('--length', '0'), "'--length'"), (('--window', '1', '--window', '0'), "'--window'"),
    (('--length', '1'), "byte documents require at least 1 byte pair (eval glob 'eval.bin', byte budget 1)"),
], ids = ['length', 'window', 'budget'])
def test_bench_eval_invalid_options(workspace, saved_model, run_cli, monkeypatch, forbid_call, extra, fragment):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    code, _, stderr = run_cli('bench', 'eval', str(saved_model), 'score.json', '--data', 'eval.bin', *extra)
    # the error box wraps long messages
    assert code == 1 and fragment in ' '.join(stderr.replace('│', '').split())
    assert not (workspace / 'score.json').exists()

@pytest.mark.parametrize('command', [
    ('bench', 'eval', '{}', 'model.safetensors', '--data', 'eval.bin'),
    ('bench', 'bench', '{}', './model.safetensors', '11'),
    ('generate', '{}', 'model.safetensors', 'prompt', '11'),
], ids = ['eval', 'bench', 'generate'])
def test_output_cannot_replace_checkpoint(workspace, saved_model, run_cli, monkeypatch, forbid_call, command):
    from tmt.runtime import checkpoint

    original = saved_model.read_bytes()
    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    code, _, stderr = run_cli(*(str(saved_model) if part == '{}' else part for part in command))
    assert code == 1 and 'is the checkpoint' in stderr
    assert saved_model.read_bytes() == original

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

    cola = workspace / expected[0]
    cola.parent.mkdir(parents = True, exist_ok = True)
    cola.write_text('toy\t1\t\tWe run.\n')
    monkeypatch.setattr(benchmark, 'benchmark', score)
    code, _, stderr = run_cli('bench', 'bench', str(saved_model), 'score.json', '7', *extra)
    assert code == 0, stderr
    assert calls == [expected]
    assert json.loads((workspace / 'score.json').read_text()) == {'bpb': {'full': {'bpb': 1}}, 'cola': []}

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--epochs', '0'), "'--epochs'"),
    (('--split', '-0.1'), "'--split' must be between 0 and 1"),
    (('--split', '1.5'), "'--split' must be between 0 and 1"),
    (('--split', 'nan'), "'--split' must be between 0 and 1"),
    (('--data', 'missing.tsv'), "CoLA file 'missing.tsv' does not exist"),
], ids = ['epochs', 'split-low', 'split-high', 'split-nan', 'missing-cola'])
def test_bench_bench_invalid_options_before_checkpoint_load(workspace, saved_model, run_cli, monkeypatch, forbid_call, extra, fragment):
    from tmt.runtime import checkpoint

    (workspace / 'data/cola').mkdir(parents = True)
    (workspace / 'data/cola/dev.tsv').write_text('toy\t1\t\tWe run.\n')
    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    code, _, stderr = run_cli('bench', 'bench', str(saved_model), 'score.json', '11', *extra)
    assert code == 1 and fragment in stderr
    assert not (workspace / 'score.json').exists()

# generate

@pytest.mark.parametrize(('prompt', 'extra', 'fragment'), [
    ('', (), "'PROMPT' cannot be empty"), ('\udcff', (), "'PROMPT' is not valid UTF-8"),
    ('prompt', ('--length=-1', ), "'--length' cannot be negative"), ('prompt', ('--temp=nan', ), "'--temp' should be finite"),
    ('prompt', ('--temp=inf', ), "'--temp' should be finite"), ('prompt', ('--temp=-inf', ), "'--temp' should be finite"),
], ids = ['empty', 'utf8', 'length', 'nan', 'inf', '-inf'])
def test_generate_invalid_options(workspace, saved_model, run_cli, monkeypatch, forbid_call, prompt, extra, fragment):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    code, _, stderr = run_cli('generate', str(saved_model), 'out.bin', prompt, '11', *extra)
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

def test_generate_missing_output_folder(workspace, saved_model, run_cli):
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
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin', '--name', 'candidate', '--steps', '3', '--length', '9',
        '--intervals', '2', '3', '4', '5', '--sample', 'abc', '8', '6',
    ), (('train.bin', 'eval.bin', 'dev.bin'), 'candidate', 3, (2, 3, 4, 5), ('abc', 8, 6), 9)),
    (('--eval-data', 'eval.bin'), (('data/train/**', 'eval.bin', 'data/dev/**'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
    (('--dev-data', 'dev.bin'), (('data/train/**', 'data/eval/**', 'dev.bin'), 'model', 10000, INTERVALS, SAMPLE, 8192)),
], ids = ['defaults', 'options', 'eval', 'dev'])
def test_sweep_dispatch(workspace, run_cli, monkeypatch, extra, expected):
    from tmt.runtime import runtime

    for folder in ('train', 'eval', 'dev'):
        (workspace / 'data' / folder).mkdir(parents = True)
        (workspace / 'data' / folder / 'a').write_bytes(b'abcd')

    calls = []
    monkeypatch.setattr(runtime, 'sweep', lambda *args: calls.append(args))
    code, _, stderr = run_cli('sweep', 'grid.json', 'model.json', 'results', '7', *extra)
    assert code == 0, stderr
    data, name, steps, intervals, sample, length = expected
    assert calls == [(
        *data, Path('grid.json'), Path('model.json'), Path('results'),
        name, 7, steps, intervals, sample, length,
    )]
