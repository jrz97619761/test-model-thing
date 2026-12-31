from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import signal
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

import helpers.util as helpers

from tmt.model.blocks import BLOCKS, Block, TMT0Block, FwdOutput
from tmt.util import configs
from tmt.util.base.types import Entry
from tmt.util.base.errors import TMTError

from tmt.runtime import runtime

INTERVALS = (100, 500, 1000, 500)
SAMPLE = ('The ', 11, 256)
LONG = 'long' * 30
TRAIN_START = ('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin')
COLA = 'toy\t1\t\tWe run.\n'

## init ##

@pytest.mark.parametrize('args', [
    (), ('nested/ws', )
], ids = ['cwd', 'nested'])
def test_init_setup(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    args: helpers.CLIArgs
):
    from tmt.util import configs
    from tmt.runtime import checkpoint, runtime

    result = run_cli('init', *args)
    assert result.zero(), result.stderr

    root = mock_workspace.set_cwd(*args)
    assert json.loads(root.read(root.config)) == configs.DEFAULT_CONFIG.dump()
    assert json.loads(root.read(root.grid)) == configs.DEFAULT_GRID

    # the written files load back as the sweep reads them
    config = checkpoint.load_config(root.get(root.config))
    assert config == configs.DEFAULT_CONFIG
    runtime.validate_grid(json.loads(root.read(root.grid)), config)

    assert root.iternames() == {'model.json', 'grid.json', 'data', 'runs'}
    assert root.iternames('data') == {'train', 'eval', 'dev', 'cola'}

@pytest.mark.parametrize(('answer', 'keep'), [
    ('n', True), ('y', False)
], ids = ['declined', 'accepted'])
def test_init_overwrites_files(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    answer: str, keep: bool
):
    mock_workspace.write(mock_workspace.grid, 'existing')

    result = run_cli('init', input = f'{answer}\n')
    assert result.zero(), result.stderr

    assert (mock_workspace.read(mock_workspace.grid) == 'existing') == keep
    assert mock_workspace.is_file(mock_workspace.config)
    assert mock_workspace.is_dir(mock_workspace.runs)

@pytest.mark.parametrize(('flags', 'answer', 'keep'), [
    ((), 'y', True), (('--wipe', ), 'n', True), (('--wipe', ), 'y', False),
], ids = ['default', 'wipe-declined', 'wipe-accepted'])
def test_init_wipes_folders(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    flags: helpers.CLIArgs, answer: str, keep: bool
):
    result = run_cli('init')
    assert result.zero(), result.stderr

    mock_workspace.mkdir('runs/old')
    saved = (f'runs/old/{mock_workspace.checkpoint}', 'data/train/doc.bin')

    for subpath in saved: mock_workspace.write(subpath, b'saved')

    # 2 file prompts, then with --wipe 1 prompt each for runs and the 4 data folders
    result = run_cli('init', *flags, input = f'{answer}\n' * 7)
    assert result.zero(), result.stderr

    assert (result.stdout + result.stderr).count('Wipe directory') == (5 if flags else 0)

    for subpath in saved: assert mock_workspace.exists(subpath) == keep
    assert mock_workspace.is_dir(mock_workspace.runs)
    assert mock_workspace.iternames('data') == {'train', 'eval', 'dev', 'cola'}

def test_init_skips_wiping_symlinks(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    mock_workspace.mkdir('outside')
    mock_workspace.write('outside/kept.bin', b'kept')

    mock_workspace.mkdir('ws')
    mock_workspace.symlink('ws/runs', 'outside')

    result = run_cli('init', 'ws', '--wipe', input = 'y\n' * 7)
    assert result.zero(), result.stderr

    assert f'Symlink {mock_workspace.resolve('ws') / mock_workspace.runs} detected' in result.stderr
    assert 'Wipe directory' not in result.stderr

    assert mock_workspace.is_symlink('ws/runs')
    assert mock_workspace.resolve('ws/runs') == mock_workspace.resolve('outside')

    assert mock_workspace.read('outside/kept.bin', binary = True) == b'kept'

@pytest.mark.parametrize('path', [
    'exp[draft]', 'tag[/b]', LONG
], ids = ['opening', 'closing', 'long'])
def test_init_prints_paths(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    path: str
):
    # brackets in the path would be read as rich markup and dropped from the output
    from tmt.util.base import texts

    grid = f'{path}/{mock_workspace.grid}'
    mock_workspace.mkdir(path)
    mock_workspace.write(grid, 'existing')

    result = run_cli('init', path, input = 'n\n')
    assert result.check(helpers.CLIResult(), stdout = result.equal, stderr = result.ignore)

    assert mock_workspace.read(grid) == 'existing'
    assert f'Overwrite file {mock_workspace.resolve(grid)}?' in texts.unwrap(result.stderr)

    # stderr is not a terminal here, so a wrapped success line would break the path across lines
    assert str(mock_workspace.resolve(path)) in result.stderr

## tokenizer ##

@pytest.mark.parametrize('format', [
    'huggingface', 'tiktoken'
])
def test_tokenizer_convert(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    format: str
):
    if format == 'huggingface':
        mock_workspace.write('source', json.dumps({'model': {'type': 'BPE', 'merges': ['a b']}}))
    else:
        rows = [(bytes([i]), i) for i in range(256)] + [(b'ab', 256)]
        mock_workspace.write('source', ''.join(f'{base64.b64encode(token).decode()} {rank}\n' for token, rank in rows))

    args = ('tokenizer', 'convert', format, 'source', 'merges.json')

    result = run_cli(*args)
    assert result.zero(), result.stderr

    assert json.loads(mock_workspace.read('merges.json')) == {'merges': [[97, 98]]}
    mock_workspace.write('merges.json', 'kept')

    result = run_cli(*args, input = 'n\n')
    assert result.check(
        helpers.CLIResult(1, stderr = 'converted'),
        stderr = lambda r, e: e not in r.lower()
    )

    assert mock_workspace.read('merges.json') == 'kept'

    result = run_cli(*args, input = 'y\n')
    assert result.check(
        helpers.CLIResult(0, stderr = 'converted'),
        stderr = lambda r, e: e in r.lower()
    )

    assert json.loads(mock_workspace.read('merges.json')) == {'merges': [[97, 98]]}

@pytest.mark.parametrize(('format', 'contents', 'fragment'), [
    ('huggingface', b'{"model": {"type": "WordPiece", "merges": ["a b"]}}', 'instead of unequal objects WordPiece != BPE'),
    ('huggingface', b'{"model": {"type": "BPE", "merges": []}}', 'for merges in tokenizer file bad, instead of array which is empty'),
    ('tiktoken', b'not valid ranks', 'Invalid tiktoken rank file'),
    ('tiktoken', b'\xff\xfe 0\n', 'Received invalid UTF8 text: bad'),
], ids = ['wordpiece', 'empty', 'ranks', 'binary'])
def test_tokenizer_convert_invalid(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    format: str, contents: bytes, fragment: str
):
    mock_workspace.write('bad', contents)

    result = run_cli('tokenizer', 'convert', format, 'bad', 'out.json')
    assert result.error(fragment)
    assert result.notraceback()

    assert not mock_workspace.exists('out.json')

## train ##

@pytest.mark.parametrize('option', ['--run', '--name'])
@pytest.mark.parametrize('name', ['', '.', '..', '../x', '/absolute', 'nested/name', 'nested\\name'])
def test_train_invalid_run_name(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    option: str, name: str
):
    before = set(base_workspace.iterdir())

    result = run_cli(*TRAIN_START, option, name)
    assert result.error('Received invalid filename:')

    assert set(base_workspace.iterdir()) == before

@pytest.mark.parametrize(('seed', 'options', 'fragment'), [
    ('-1', (), "Expected valid seed >= 0"), (str(2**64), (), "Expected valid seed >= 0"),
    ('11', ('--sample', 'The ', '-1', '4'), '--sample SEED'), ('11', ('--sample', 'The ', str(2**64), '4'), '--sample SEED'),
    ('11', ('--steps', '0'), '--steps'), ('11', ('--length', '0'), '--length'),
    ('11', ('--intervals', '0', '1', '1', '1'), '--intervals LOG'), ('11', ('--intervals', '1', '-1', '1', '1'), '--intervals SAVE'),
    ('11', ('--intervals', '1', '1', '0', '1'), '--intervals EVAL'), ('11', ('--intervals', '1', '1', '1', '0'), '--intervals SAMPLE'),
    ('11', ('--sample', 'The ', '11', '0'), '--sample LENGTH'), ('11', ('--sample', '', '11', '4'), '--sample PROMPT'),
])
def test_train_invalid_inputs(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: str, options: helpers.CLIArgs, fragment: str
):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime.model, 'Model', forbid_call)

    args = ['train', 'start', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'bad', *options]

    result = run_cli(*args, '--', 'model.json', seed)
    assert result.error(fragment)

    assert not base_workspace.exists(base_workspace.runs)

def test_train_start_preserves_checkpoint(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    from tmt.runtime import runtime

    folder = 'runs/named'
    checkpoint = f'{folder}/{base_workspace.checkpoint}'

    base_workspace.mkdir(folder)
    base_workspace.write(checkpoint, b'original checkpoint')

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)

    result = run_cli(*TRAIN_START, '--run', 'named')
    assert result.error('Received existing path')

    assert base_workspace.read(checkpoint, binary = True) == b'original checkpoint'
    assert list(base_workspace.iterdir(folder)) == [base_workspace.get(checkpoint)]

@pytest.mark.parametrize('contents', [
    '[]', '"merges"', 'null'
], ids = ['list', 'string', 'null'])
def test_train_invalid_bpe(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    contents: str
):
    from tmt.runtime import runtime

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    base_workspace.write('bpe.json', contents)

    result = run_cli(*TRAIN_START, '--bpe', 'bpe.json')
    assert result.error('Expected type dict for BPE tokenizer bpe.json')
    assert result.notraceback()
    
    assert not base_workspace.exists(base_workspace.runs)

@pytest.mark.parametrize('data', [
    ('--data', 'missing/*', '--eval-data', 'eval.bin'),
    ('--data', 'train.bin', '--eval-data', 'missing/*')
], ids = ['train', 'eval'])
def test_train_invalid_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    data: helpers.CLIArgs
):
    args = ['train', 'start', 'model.json', '11', '--run', 'retry', '--steps', '1']

    result = run_cli(*args, *data)
    assert result.check(helpers.CLIResult(1), stderr = result.ignore)

    assert not base_workspace.exists('runs/retry')

    result = run_cli(*args, '--data', 'train.bin', '--eval-data', 'eval.bin')
    assert result.zero(), result.stderr

    root = base_workspace.set_cwd('runs/retry')
    assert root.is_file(base_workspace.checkpoint)

    manifest = json.loads(root.read(f'manifest/model/manifest.json'))

    assert manifest['run']['status'] == 'complete'
    assert manifest['progress']['completed'] == 1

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
def test_cli_missing_glob(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    mock_data: helpers.MockData,
    command: helpers.CLIArgs, filled: helpers.CLIArgs, role: str
):
    from tmt.runtime import checkpoint

    result = run_cli('init')
    assert result.zero(), result.stderr

    mock_workspace.write(mock_workspace.checkpoint, b'not loaded')
    mock_data(*filled)

    monkeypatch.setattr(checkpoint, 'load', forbid_call)
    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)

    before = sorted(mock_workspace.rglob('*'))
    
    result = run_cli(*command)
    assert result.error(f'Received glob {role} with no matching files: data/{role}/**')

    assert sorted(mock_workspace.rglob('*')) == before

@pytest.mark.parametrize(('command', 'data', 'role'), [
    (('train', 'start', 'model.json', '11'), ('--data', 'empty/**', '--eval-data', 'eval.bin'), 'train'),
    (('train', 'start', 'model.json', '11'), ('--data', 'train.bin', '--eval-data', 'empty/**'), 'eval'),
    (('sweep', 'grid.json', 'model.json', 'out', '11'), ('--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'empty/**'), 'dev'),
], ids = ['start-train', 'start-eval', 'sweep-dev'])
def test_cli_empty_glob(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs, data: helpers.CLIArgs, role: str
):
    from tmt.runtime import runtime

    base_workspace.mkdir('empty')
    for name in ('a.bin', 'b.bin'): base_workspace.write(f'empty/{name}', b'')

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    monkeypatch.setattr(runtime, 'sweep', forbid_call)

    before = sorted(base_workspace.rglob('*'))

    result = run_cli(*command, *data)
    assert result.error(f'Received glob {role} with only empty files: empty/**')

    assert sorted(base_workspace.rglob('*')) == before

@pytest.mark.parametrize(('eval_data', 'extra', 'fragment'), [
    (b'efgh', ('--length', '1'), 'Byte documents (eval glob \'eval.bin\', byte budget 1)'),
    (b'AB', ('--length', '2', '--bpe', 'bpe.json'), 'Eval glob \'eval.bin\' has no next-token target within the byte budget 2 after tokenization'),
], ids = ['byte', 'bpe'])
def test_train_empty_eval_targets(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    eval_data: bytes, extra: helpers.CLIArgs, fragment: str
):
    from tmt.runtime import runtime

    base_workspace.write('eval.bin', eval_data)
    base_workspace.write('bpe.json', json.dumps({'merges': [[65, 66]]}))

    monkeypatch.setattr(runtime.model.Model, 'train_step', forbid_call)

    result = run_cli(*TRAIN_START, '--run', 'short', *extra)
    assert result.error(fragment)

    assert not base_workspace.exists(base_workspace.runs)

@pytest.fixture
def training_runs(record_call_helper: helpers.RecordCallHelper) -> helpers.RecordCall:
    from tmt.runtime import runtime

    return record_call_helper(runtime, 'TrainingRun', SimpleNamespace(run = lambda: None))

@pytest.mark.parametrize(('extra', 'expected'), [
    (('--run', 'named'), 'runs/named/model.safetensors'),
    (('--run', 'named', '--name', 'custom'), 'runs/named/custom.safetensors'),
    ((), 'runs/fixed/model.safetensors'),
], ids = ['run', 'name', 'stamp'])
def test_train_start_dispatch(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, training_runs: helpers.RecordCall,
    extra: helpers.CLIArgs, expected: str
):
    from tmt.util import files

    monkeypatch.setattr(files, 'stamp', lambda _: 'fixed')
    
    result = run_cli('train', 'start', 'model.json', '13', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = training_runs

    assert args[0] == Path(expected)
    assert args[1:3] == ('train.bin', 'eval.bin')
    assert args[3] is not None and args[4] is None
    assert args[5:] == (13, 2, INTERVALS, SAMPLE)

    assert callable(kwargs.pop('callback'))
    assert kwargs == {'resume': False, 'max_bytes': 8192, 'keep_best': False, 'time_limit': None}

def test_train_long_path_single_line(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    training_runs: helpers.RecordCall
):
    result = run_cli(*TRAIN_START, '--run', LONG)
    assert result.zero(), result.stderr

    # stderr is not a terminal here, so a wrapped path would break across lines
    assert str(base_workspace.get(f'runs/{LONG}/model.safetensors').resolve()) in result.stderr

@pytest.mark.parametrize(('extra', 'data'), [
    ((), ('data/train/**', 'data/eval/**')),
    (('--data', 'train.bin'), ('train.bin', 'data/eval/**')),
    (('--eval-data', 'eval.bin'), ('data/train/**', 'eval.bin')),
], ids = ['defaults', 'train', 'eval'])
def test_train_resume_dispatch(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, mock_data: helpers.MockData,
    training_runs: helpers.RecordCall,
    extra: helpers.CLIArgs, data: helpers.CLIArgs
):
    mock_data('train', 'eval')
    
    result = run_cli('train', 'resume', 'model.safetensors', '13', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = training_runs
    assert callable(kwargs.pop('callback'))

    assert args == (Path('model.safetensors'), *data, None, None, 13, 10000, INTERVALS, SAMPLE)
    assert kwargs == {'resume': True, 'max_bytes': 8192, 'keep_best': False, 'time_limit': None}
    assert 'No manifest for model.safetensors, using the defaults' in result.stderr

## train list ##

@pytest.mark.parametrize('module', ['block', 'loss'])
def test_train_list(
    run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    module: str
):
    from tmt.model.blocks import BLOCKS
    from tmt.model.losses import LOSSES
    from tmt.util.base.types import Entry

    registry, other = (BLOCKS, LOSSES) if module == 'block' else (LOSSES, BLOCKS)

    monkeypatch.setitem(registry, 'probe[x]', Entry(object, 'Listed [here].'))
    monkeypatch.setitem(other, 'unlisted', Entry(object, 'Other registry.'))

    result = run_cli('train', 'list', module)
    assert result.zero(), result.stderr

    assert result.stdout.splitlines() == [f'{name}: {entry.desc}' for name, entry in registry.items()]
    assert result.stdout.splitlines()[-1] == 'probe[x]: Listed [here].'

## train inspect ##

def test_inspect_checkpoint_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture
):
    from tmt.runtime.checkpoint import load

    result = run_cli('train', 'inspect', str(checkpoint))
    assert result.zero(), result.stderr

    summary = json.loads(result.stdout)

    assert summary['opt_step'] == 0 and summary['param_count'] > 0
    assert summary['config'] == load(checkpoint).config.dump()
    assert summary['config']['core']['vocab'] == 257
    assert summary['run'] is None

    manifest = base_workspace.set_cwd('manifest/model')
    manifest.mkdir('')
    manifest.write('manifest.json', json.dumps({'run': {'status': 'complete'}, 'training': {'seed': 17}, 'progress': {'completed': 23}}))
    
    result = run_cli('train', 'inspect', str(checkpoint))
    assert result.zero(), result.stderr

    assert json.loads(result.stdout)['run'] == {'status': 'complete', 'seed': 17, 'completed': 23}

@pytest.mark.parametrize('record', ['{', '[]', '{}', '{"run": {}, "training": [], "progress": {}}'])
def test_inspect_invalid_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    record: str
):
    manifest = base_workspace.set_cwd('manifest/model')
    manifest.mkdir('')
    manifest.write('manifest.json', record)

    result = run_cli('train', 'inspect', str(checkpoint))
    assert result.check(helpers.CLIResult(1, stderr = 'of type'), stdout = result.notexists)

def test_inspect_invalid_checkpoint(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    base_workspace.write('invalid.safetensors', b'invalid')
    
    result = run_cli('train', 'inspect', 'invalid.safetensors')
    assert result.check(helpers.CLIResult(1, stderr = 'Checkpoint header length'), stdout = result.notexists)

## bench ##

def test_eval_empty_targets(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture
):
    result = run_cli('bench', 'eval', str(checkpoint), base_workspace.score, '--data', 'eval.bin', '--length', '2', '--window', '1')
    assert result.zero(), result.stderr

    score = json.loads(base_workspace.read(base_workspace.score))

    assert score['inputs'] == 2
    assert score['full']['targets'] == score['full']['scored_bytes'] == 1
    assert score['windows'][0]['window'] == 1

    base_workspace.write('short.bin', b'x')

    result = run_cli('bench', 'eval', str(checkpoint), 'missing.json', '--data', 'short.bin')
    assert result.error('for Byte documents')

    assert not base_workspace.exists('missing.json')

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--length', '0'), '--length'), (('--window', '1', '--window', '0'), '--window'),
    (('--length', '1'), 'Expected positive number > 0 for Byte documents (eval glob \'eval.bin\', byte budget 1)'),
], ids = ['length', 'window', 'budget'])
def test_eval_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    extra: helpers.CLIArgs, fragment: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('bench', 'eval', str(checkpoint), base_workspace.score, '--data', 'eval.bin', *extra)
    assert result.error(fragment)

    assert not base_workspace.exists(base_workspace.score)

@pytest.mark.parametrize('command', [
    ('bench', 'eval', '{}', 'model.safetensors', '--data', 'eval.bin'),
    ('bench', 'bench', '{}', './model.safetensors', '11'),
    ('generate', '{}', 'model.safetensors', 'prompt', '11'),
], ids = ['eval', 'bench', 'generate'])
def test_output_existing_checkpoint(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    original = base_workspace.read(base_workspace.checkpoint, binary = True)
    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli(*(str(checkpoint) if part == '{}' else part for part in command))
    assert result.error('identical source and output paths')

    assert base_workspace.read(base_workspace.checkpoint, binary = True) == original

@pytest.mark.parametrize('command', [
    ('bench', 'eval', '{}', 'missing/score.json'),
    ('bench', 'bench', '{}', 'missing/score.json', '11'),
    ('generate', '{}', 'missing/out.bin', 'x', '11'),
], ids = ['eval', 'bench', 'generate'])
def test_output_invalid_parent(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)
    
    result = run_cli(*(str(checkpoint) if part == '{}' else part for part in command))
    assert result.error('path with invalid parent directory')

@pytest.mark.parametrize(('extra', 'expected', 'subpath'), [
    ((), ('data/cola/dev.tsv', 7, 1, 0.5), 'data/cola'),
    (('--data', 'cola.tsv', '--epochs', '2', '--split', '0.25'), ('cola.tsv', 7, 2, 0.25), ''),
], ids = ['defaults', 'options'])
def test_bench_dispatch(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, record_call_helper: helpers.RecordCallHelper,
    extra: helpers.CLIArgs, expected: tuple[str | int | float, ...], subpath: str
):
    from tmt.runtime import benchmark

    base_workspace.mkdir(subpath, exist_ok = True)
    base_workspace.write(expected[0], COLA)

    calls = record_call_helper(benchmark, 'benchmark', {'bpb': {'full': {'bpb': 1}}, 'cola': []})

    result = run_cli('bench', 'bench', str(checkpoint), base_workspace.score, '7', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = calls
    assert callable(kwargs.pop('callback'))
    assert (args[1:], kwargs) == (expected, {})
    written = json.loads(base_workspace.read(base_workspace.score))
    source = written.pop('source')

    assert written == {'bpb': {'full': {'bpb': 1}}, 'cola': []}
    assert source['checkpoint'] == str(checkpoint.resolve()) and source['opt_step'] == 0
    assert (source['seed'], source['epochs'], source['split']) == expected[1:]

@pytest.mark.parametrize(('extra', 'fragment'), [
    (('--epochs', '0'), 'Expected positive number > 0 for --epochs'),
    (('--split', '-0.1'), 'Expected number within bounds >= 0 for --split'),
    (('--split', '1.5'), 'Expected number within bounds <= 1 for --split'),
    (('--split', 'nan'), 'Expected finite number (neither infinity nor NaN) for --split'),
    (('--data', 'missing.tsv'), 'Received nonexistent path: missing.tsv'),
], ids = ['epochs', 'split-low', 'split-high', 'split-nan', 'missing-cola'])
def test_bench_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    extra: helpers.CLIArgs, fragment: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    cola = base_workspace.set_cwd('data/cola')
    cola.mkdir('')
    cola.write('dev.tsv', COLA)

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('bench', 'bench', str(checkpoint), base_workspace.score, '11', *extra)
    assert result.error(fragment)

    assert not base_workspace.exists(base_workspace.score)

## generate ##

@pytest.mark.parametrize(('prompt', 'extra', 'fragment'), [
    ('', (), 'Expected array which is nonempty for PROMPT'),
    ('\udcff', (), 'Caught an exception of type UnicodeEncodeError: Received invalid UTF8 text:'),
    ('prompt', ('--length=-1', ), 'Expected nonnegative number >= 0 for --length'),
    ('prompt', ('--temp=nan', ), 'Expected finite number (neither infinity nor NaN) for --temp'),
    ('prompt', ('--temp=inf', ), 'Expected finite number (neither infinity nor NaN) for --temp'),
    ('prompt', ('--temp=-inf', ), 'Expected finite number (neither infinity nor NaN) for --temp'),
], ids = ['empty', 'utf8', 'length', 'nan', 'inf', '-inf'])
def test_generate_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    prompt: str, extra: helpers.CLIArgs, fragment: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('generate', str(checkpoint), 'out.bin', prompt, '11', *extra)
    assert result.error(fragment)

    assert not base_workspace.exists('out.bin')

@pytest.mark.parametrize(('extra', 'length', 'temp'), [
    ((), 512, -1.0), (('--length', '3', '--temp', '0.75'), 3, 0.75),
], ids = ['defaults', 'options'])
def test_generate_dispatch(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, record_call_helper: helpers.RecordCallHelper,
    extra: helpers.CLIArgs, length: int, temp: float
):
    from tmt.runtime import runtime

    calls = record_call_helper(runtime, 'generate', b'out')

    result = run_cli('generate', str(checkpoint), 'out.bin', 'prompt', '11', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = calls
    assert callable(kwargs.pop('callback'))
    assert (args[1:], kwargs) == (('prompt', length, 11, temp), {})

    assert base_workspace.read('out.bin', binary = True) == b'out'

def test_generate_zero_length(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture
):
    result = run_cli('generate', str(checkpoint), 'out.bin', 'prompt', '11', '--length', '0')
    assert result.zero(), result.stderr

    assert base_workspace.read('out.bin', binary = True) == b''

@pytest.mark.parametrize(('command', 'rest'), [
    (('generate', ), ('out', 'x')), (('bench', 'bench'), ('out', )),
], ids = ['generate', 'bench'])
@pytest.mark.parametrize('seed', ['-1', str(2**64)])
def test_seed_rejected_before_checkpoint_load(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs, rest: helpers.CLIArgs, seed: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli(*command, '--', str(checkpoint), *rest, seed)
    assert result.error('seed')

    assert not base_workspace.exists('out')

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
def test_sweep_dispatch(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    mock_data: helpers.MockData, record_call_helper: helpers.RecordCallHelper,
    extra: helpers.CLIArgs, expected: tuple[str | int | tuple[str | int, ...], ...]
):
    from tmt.runtime import runtime

    mock_data('train', 'eval', 'dev')
    calls = record_call_helper(runtime, 'sweep')
    
    result = run_cli('sweep', 'grid.json', 'model.json', 'results', '7', *extra)
    assert result.zero(), result.stderr

    data, name, steps, intervals, sample, length = expected
    (args, kwargs), = calls
    assert callable(kwargs.pop('callback'))

    assert (args, kwargs) == ((
        *data, Path(base_workspace.grid), Path(base_workspace.config), Path('results'),
        name, 7, steps, intervals, sample, length,
    ), {'overrides': (), 'merges': None, 'keep_going': False, 'resume': False, 'time_limit': None})

## resume settings ##

def test_train_resume_reuses_recorded_settings(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    def record() -> dict:
        return json.loads(base_workspace.read('runs/r/manifest/model/manifest.json'))

    result = run_cli(
        'train', 'start', 'model.json', '11', '--run', 'r', '--steps', '1', '--data', 'train.bin', '--eval-data', 'eval.bin',
        '--length', '3', '--intervals', '7', '8', '9', '6', '--sample', 'a b', '5', '2'
    )
    assert result.zero(), result.stderr
    first = record()

    result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1')
    assert result.zero(), result.stderr
    assert "--data train.bin --eval-data eval.bin --length 3 --intervals 7 8 9 6 --sample 'a b' 5 2" in result.stderr

    for key in ('data', 'intervals', 'sampling'): assert record()[key] == first[key]

    # a typed flag wins over the record, even when it types the default
    result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1', '--length', '8192')
    assert result.zero(), result.stderr
    assert '--length' not in result.stderr
    assert record()['data']['eval']['max_bytes'] == 8192
    assert record()['intervals'] == first['intervals']

def test_train_resume_of_a_kept_best(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    main, best = 'runs/r/model.safetensors', 'runs/r/model.best.safetensors'

    def record(name: str) -> dict:
        return json.loads(base_workspace.read(f'runs/r/manifest/{name}/manifest.json'))

    def resume(path: str) -> helpers.CLIResult: return run_cli('train', 'resume', path, '11', '--steps', '1')

    result = run_cli(
        *TRAIN_START, '--run', 'r', '--steps', '1', '--keep-best',
        '--length', '3', '--intervals', '7', '8', '9', '6', '--sample', 'a b', '5', '2'
    )
    assert result.zero(), result.stderr
    first = record('model')

    result = resume(best)
    assert result.zero(), result.stderr
    assert f'using the data and reporting settings of {main}, without --keep-best' in result.stderr
    assert f'Resuming overwrites {best}' in result.stderr

    for key in ('data', 'intervals', 'sampling'): assert record('model.best')[key] == first[key]
    assert 'keep_best' not in record('model.best')['training']
    assert not base_workspace.exists('runs/r/manifest/model/best.json')

    # the run still keeps its best, but that file has been trained on by itself since
    assert resume(main).error('is not a best this run saved')

    # a new best takes the name, so the manifest of the weights that were there is set aside
    base_workspace.unlink(best)
    result = resume(main)
    assert result.zero(), result.stderr
    assert base_workspace.exists('runs/r/manifest/model/best.json')
    assert not base_workspace.exists('runs/r/manifest/model.best/manifest.json')

@pytest.mark.parametrize('contents', ['{', '[]'], ids = ['json', 'type'])
def test_train_resume_damaged_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path, run_cli: helpers.CLIFixture,
    training_runs: helpers.RecordCall, contents: str
):
    base_workspace.mkdir('manifest/model')
    base_workspace.write('manifest/model/manifest.json', contents)

    typed = (
        'train', 'resume', 'model.safetensors', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--length', '3',
        '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '1', '--no-keep-best'
    )
    result = run_cli(*typed)
    assert result.zero(), result.stderr

    # one setting left to the record
    assert run_cli(*typed[:-1]).error('manifest/model/manifest.json')

    with pytest.raises(TMTError) as error: runtime.recorded_settings(checkpoint)
    assert error.value.__cause__ is None  # no traceback

@pytest.fixture
def messages(monkeypatch: pytest.MonkeyPatch) -> io.StringIO:
    # click drops what it captured when an interrupt passes through it, so keep the console's output apart
    from rich.console import Console
    from tmt.cli import setup

    output = io.StringIO()
    console = Console(file = output)
    monkeypatch.setattr(setup, 'console', lambda: console)

    return output

@pytest.mark.parametrize('stage', ['__init__', 'run'], ids = ['loading', 'unsaved'])
def test_train_interrupt_before_any_save(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    messages: io.StringIO, stage: str
):
    def interrupt(*args, **kwargs): raise KeyboardInterrupt
    monkeypatch.setattr(runtime.TrainingRun, stage, interrupt)

    assert run_cli(*TRAIN_START, '--run', 'r').error('TMT interrupted')
    assert 'saved' not in messages.getvalue()

def test_train_interrupt_names_the_saved_checkpoint(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    messages: io.StringIO
):
    step = runtime.model.Model.train_step

    def interrupted(*args):
        signal.raise_signal(signal.SIGINT)
        return step(*args)

    monkeypatch.setattr(runtime.model.Model, 'train_step', interrupted)
    saved = base_workspace.resolve('runs/r/model.safetensors')

    assert run_cli(*TRAIN_START, '--run', 'r', '--steps', '3').code == 1
    assert f'Checkpoint saved at opt step 1\nPath: {saved}' in messages.getvalue()

    assert run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '3').code == 1
    assert f'Checkpoint saved at opt step 2\nPath: {saved}' in messages.getvalue()

SWEEP = (
    'sweep', 'grid.json', 'model.json', 'out', '7', '--steps', '1',
    '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
)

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

@pytest.mark.parametrize(('stage', 'resumable'), [('sweep_run', True), ('plan_sweep', False)], ids = ['training', 'planning'])
def test_sweep_interrupt_says_how_to_resume(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    messages: io.StringIO, stage: str, resumable: bool
):
    def interrupt(*args, **kwargs): raise KeyboardInterrupt
    monkeypatch.setattr(runtime, stage, interrupt)

    assert run_cli(*SWEEP).code == 1
    assert (f'with --resume to finish the sweep in {base_workspace.resolve('out')}' in messages.getvalue()) is resumable

## runs ##

@pytest.fixture
def trained_runs(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture) -> helpers.MockWorkspace:
    for name, extra in (('a', ('--steps', '2')), ('b', ('--steps', '1', '--length', '3'))):
        result = run_cli(
            'train', 'start', 'model.json', '11', '--run', name, '--data', 'train.bin', '--eval-data', 'eval.bin', *extra
        )
        assert result.zero(), result.stderr

    return base_workspace

def test_runs_compares_what_differs(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli('runs', '--sort', 'step', '--format', 'markdown')
    assert result.zero(), result.stderr

    header, _, *rows, _, note = result.stdout.splitlines()
    assert [cell.strip() for cell in header.split('|')[1:-1]] == ['run', 'status', 'step', 'params', 'eval bpb', 'best', 'upd/s']
    assert [row.split('|')[1].strip() for row in rows] == ['runs/b', 'runs/a']

    # the two runs scored different byte budgets
    assert [row.split('|')[5].strip().endswith('*') for row in rows].count(True) == 1
    assert note.startswith('* measured on different data')

def test_runs_json_and_damage(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    trained_runs.write('runs/a/manifest/model/manifest.json', '{')
    trained_runs.write('runs/b/manifest/model/eval.jsonl', trained_runs.read('runs/b/manifest/model/eval.jsonl') + '{"full":')

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr

    broken, whole = json.loads(result.stdout)
    assert (broken['run'], broken['status'], broken['eval_bpb']) == ('runs/a', 'unreadable', None)
    assert (whole['status'], whole['step'], whole['settings']['seed']) == ('complete', 1, 11)
    assert whole['params'] > 0 and whole['eval_bpb'] == whole['best_bpb']

    one = run_cli('runs', 'runs/b/model.safetensors', '--format', 'json')
    assert [row['status'] for row in json.loads(one.stdout)] == ['complete']

def test_runs_best_only_over_the_latest_eval_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    scores = iter([5.0, 1.0, 4.0])
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': next(scores), 'scored_bytes': 3}})
    base_workspace.write('easy.bin', b'aaaa')

    result = run_cli(*TRAIN_START, '--run', 'r', '--steps', '1')
    assert result.zero(), result.stderr

    for data in ('easy.bin', 'eval.bin'):
        result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1', '--eval-data', data)
        assert result.zero(), result.stderr

    row, = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert row['best_bpb'] == 4.0

def marked_runs(run_cli: helpers.CLIFixture) -> list[str]:
    rows = run_cli('runs', '--format', 'markdown').stdout.splitlines()
    return [row.split('|')[1].strip() for row in rows if row.startswith('|') and '*' in row]

def test_runs_identifies_eval_data_by_content(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    def start(name: str, data: str) -> None:
        result = run_cli('train', 'start', 'model.json', '11', '--run', name, '--steps', '1', '--data', 'train.bin', '--eval-data', data)
        assert result.zero(), result.stderr

    base_workspace.write('copy.bin', base_workspace.read('eval.bin', binary = True))
    start('a', 'eval.bin')
    start('b', 'copy.bin')

    assert marked_runs(run_cli) == []

    base_workspace.write('eval.bin', b'mnop')
    start('c', 'eval.bin')
    assert marked_runs(run_cli) == ['runs/c']

def test_runs_identifies_dev_data_by_content(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('copy.bin', base_workspace.read('dev.bin', binary = True))

    for output, data in (('out', 'dev.bin'), ('other', 'copy.bin')):
        result = run_cli(*SWEEP[:3], output, *SWEEP[4:-1], data)
        assert result.zero(), result.stderr

    assert marked_runs(run_cli) == []

def test_runs_leaves_out_scores_that_do_not_name_their_data(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    log = 'runs/a/manifest/model/eval.jsonl'
    rows = [json.loads(line) for line in trained_runs.read(log).splitlines()]
    trained_runs.write(log, ''.join(json.dumps({key: row[key] for key in row if key != 'data'}) + '\n' for row in rows))

    old, new = json.loads(run_cli('runs', '--format', 'json').stdout)

    assert (old['status'], old['eval_bpb'], old['best_bpb']) == ('complete', None, None)
    assert new['eval_bpb'] is not None

def test_runs_empty_workspace(run_cli: helpers.CLIFixture):
    result = run_cli('runs')
    assert result.check(helpers.CLIResult(0, stderr = 'No runs found.'), stdout = helpers.CLIResult.equal), result.stderr

def test_runs_baseline_curve_and_samples(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(
        'train', 'start', 'model.json', '12', '--run', 'c', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2',
        '--intervals', '1', '9', '1', '1', '--sample', 'a', '1', '3'
    )
    assert result.zero(), result.stderr

    result = run_cli('runs', 'runs/c', '--baseline', 'runs/a', '--curve', '--samples', '--format', 'json')
    assert result.zero(), result.stderr

    first, second = json.loads(result.stdout)
    assert [first['run'], second['run']] == ['runs/a', 'runs/c']
    assert len(second['history']['loss']) == len(second['history']['bpb']) == 2
    assert isinstance(second['sample'], str) and 'sample' not in first

    result = run_cli('runs', '--baseline', 'runs/a', '--curve', '--samples', '--format', 'markdown')
    rows = {row.split('|')[1].strip(): [cell.strip() for cell in row.split('|')] for row in result.stdout.splitlines() if row.startswith('| runs/')}
    header = [cell.strip() for cell in result.stdout.splitlines()[0].split('|')]
    delta = header.index('vs base')

    assert rows['runs/a'][delta] == '+0.0000' and rows['runs/c'][delta].startswith(('+', '-'))
    assert rows['runs/b'][delta] == '-'  # scored on a different byte budget
    assert 'sample at opt step 2:' in result.stdout

    assert run_cli('runs', '--baseline', 'runs').error('--baseline should name one run')

def test_runs_by_seed(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(
        'train', 'start', 'model.json', '12', '--run', 'c', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2'
    )
    assert result.zero(), result.stderr

    scores = {row['run']: row['eval_bpb'] for row in json.loads(run_cli('runs', '--format', 'json').stdout)}
    merged, alone = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)

    assert (merged['run'], merged['seeds'], alone['run'], alone['seeds']) == ('runs/a +1', 2, 'runs/b', 1)
    assert merged['eval_bpb'] == pytest.approx((scores['runs/a'] + scores['runs/c']) / 2)
    assert merged['spread']['bpb'] == pytest.approx(abs(scores['runs/a'] - scores['runs/c']) / math.sqrt(2))
    assert 'seed' not in merged['settings'] and alone['spread'] == {}

def test_sweep_prints_ranking(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('grid.json', json.dumps({'core': {'dim': [4, 8]}, 'seed': [11, 22]}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '7', '--steps', '1',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )
    assert result.zero(), result.stderr

    header, *rows, by_dim, best = result.stdout.splitlines()
    rows = [dict(zip(('run', 'status', 'step', 'params', 'eval', 'best', 'dev'), row.replace(',', '').split())) for row in rows]

    scores = [float(row['dev']) for row in rows]
    assert 'dev bpb' in header and len(rows) == 4 and scores == sorted(scores)
    assert by_dim.startswith('By core.dim: ') and by_dim.count('(n=2)') == 2
    assert best == f'Best: {base_workspace.resolve(f'{rows[0]['run']}/{Path(rows[0]['run']).name}.safetensors')}'

## config overrides ##

def test_train_start_overrides(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(*TRAIN_START, '--steps', '1', '--run', 'r', '--set', 'core.dim=8', '--set', 'custom.tmt0.spread=2')
    assert result.zero(), result.stderr

    model = json.loads(base_workspace.read('runs/r/manifest/model/manifest.json'))['model']
    assert (model['core']['dim'], model['custom'][0]['data']['spread']) == (8, 2)

    assert run_cli(*TRAIN_START, '--run', 'q', '--set', 'core.dim=big').error('config.core.dim')
    assert not base_workspace.exists('runs/q')

## config grid ##

def test_config_grid(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    mock = helpers.MockConfig()
    wide = mock.override({'core.dim': 8, 'custom.tmt0.spread': 2})
    base_workspace.write('wide.json', json.dumps(wide.config.dump()))

    result = run_cli('config', 'grid', 'model.json', 'wide.json', '--seed', '11', '--seed', '22')
    assert result.zero(), result.stderr
    assert '2 configs -> 4 combinations x 2 seeds = 8 candidates' in result.stderr

    # a sweep accepts what it prints
    grid = json.loads(result.stdout)
    assert 'hparams' not in grid and grid['seed'] == [11, 22]
    axes = runtime.validate_grid(grid, mock.config)
    assert (axes[('core', 'dim')], axes[('custom', 'tmt0', 'spread')]) == ([4, 8], [4, 2])

## check ##

class DeadWeight(TMT0Block):
    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.unused = nn.Linear(config.core.dim, config.core.dim)

class NaNOutput(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x * mx.nan, states, saved)

class WrongShape(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x[:2], states, saved)

class Forgetful(Block):
    '''Counts its calls in a field that reset leaves alone.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.seen = mx.zeros(())
        self.freezeall()

    @property
    def statefields(self): return ('seen', )

    def reset(self) -> None: pass

    def __call__(self, inputs, probe):
        return FwdOutput(inputs['x'] + self.seen, {'seen': self.seen + 1}, {})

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

@pytest.mark.parametrize(('block', 'message'), [
    (DeadWeight, 'no gradient: blocks.0.unused.bias, blocks.0.unused.weight'),
    (NaNOutput, 'training: Loss is nan'),
    (WrongShape, "training: Block 'broken' (layer 0): "),
    (Forgetful, 'reset: Output after reset depends on what came before it'),
], ids = ['dead-weight', 'nan', 'shape', 'reset'])
def test_check_finds_broken_blocks(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    block: type[Block], message: str
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(block, ''))

    result = run_cli('check', 'model.json', '--set', 'modules.block=["broken"]', '--steps', '2')

    assert result.code == 1, result.stderr
    assert any(line.startswith('FAIL') and message in line for line in result.stdout.splitlines()), result.stdout
    assert set(base_workspace.iternames()) == {'model.json', 'grid.json', 'train.bin', 'eval.bin', 'dev.bin'}

def test_sweep_dry_run(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(WrongShape, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['tmt0'], ['broken']]}, 'seed': [11]}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '5', '--dry-run',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )
    assert result.code == 1, result.stderr
    assert 'SEED 5 is unused' in result.stderr

    rows = result.stdout.splitlines()
    assert rows[1].rstrip().endswith('ok') and "FAIL: Block 'broken' (layer 0)" in rows[2]
    assert rows[-1] == '1 of 2 candidates failed. Nothing was trained.'
    assert not base_workspace.exists('out')

## reproducibility ##

def test_manifest_records_what_made_it(
    trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    made = json.loads(trained_runs.read('runs/a/manifest/model/manifest.json'))['environment']
    train = str(trained_runs.resolve('train.bin'))

    assert made['data'][train] == {'bytes': 4, 'sha256': hashlib.sha256(b'abcd').hexdigest()}
    assert set(made['sources']) == {'tmt0', 'loss:tmt0'} and made['mlx'] and made['python']

    class Changed(TMT0Block): pass
    monkeypatch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))

    result = run_cli(
        'train', 'start', 'model.json', '11', '--run', 'c', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '1'
    )
    assert result.zero(), result.stderr

    header, *rows = run_cli('runs', '--format', 'markdown').stdout.splitlines()
    column = [cell.strip() for cell in header.split('|')].index('code changed')
    flags = {row.split('|')[1].strip(): row.split('|')[column].strip() for row in rows if row.startswith('| runs/')}

    assert flags == {'runs/a': '-', 'runs/b': '-', 'runs/c': 'tmt0'}

@pytest.mark.parametrize(('terminal', 'expected'), [
    (False, b'a\x1b[2J\n\xff'), (True, 'a\\x1b[2J\n\ufffd\n'.encode()),
], ids = ['piped', 'terminal'])
def test_generate_to_stdout(
    base_workspace: helpers.MockWorkspace, checkpoint: Path, run_cli: helpers.CLIFixture,
    record_call_helper: helpers.RecordCallHelper, monkeypatch: pytest.MonkeyPatch,
    terminal: bool, expected: bytes
):
    from tmt.cli import setup

    record_call_helper(runtime, 'generate', b'a\x1b[2J\n\xff')
    monkeypatch.setattr(setup, 'stdout_is_terminal', lambda: terminal)
    written = []

    monkeypatch.setattr(setup, 'binary_stdout', lambda: SimpleNamespace(write = written.append, flush = lambda: None))

    result = run_cli('generate', str(checkpoint), '-', 'prompt', '11')
    assert result.zero(), result.stderr
    assert (result.stdout.encode() if terminal else b''.join(written)) == expected

    assert not base_workspace.exists('-') and 'Path:' not in result.stderr

def test_sweep_keep_going_exits_with_failures(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(WrongShape, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['broken'], ['tmt0']]}}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '5', '--keep-going', '--steps', '1',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )

    assert result.code == 1, result.stderr
    assert 'Sweep finished in' in result.stderr and 'Sweep finished with 1 failed candidate(s)' in result.stderr
    assert result.stdout.splitlines()[-1].endswith('model_0002.safetensors')
