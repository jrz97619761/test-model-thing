from __future__ import annotations
import base64
import hashlib
import io
import itertools
import json
import math
import random
import re
import signal
import statistics
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

import helpers.util as helpers
from helpers.blocks import NarrowOutput

from tmt.model.blocks import BLOCKS, Block, TMT0Block, FwdOutput
from tmt.util import configs, files
from tmt.util.base.types import Entry
from tmt.util.base.errors import TMTError

from tmt.runtime import report, runtime, sweep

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
    from tmt.runtime import checkpoint

    result = run_cli('init', *args)
    assert result.zero(), result.stderr

    root = mock_workspace.set_cwd(*args)
    assert json.loads(root.read(root.config)) == configs.DEFAULT_CONFIG.dump()
    assert json.loads(root.read(root.grid)) == configs.DEFAULT_GRID

    # the written files load back as the sweep reads them
    config = checkpoint.load_config(root.get(root.config))
    assert config == configs.DEFAULT_CONFIG
    sweep.validate_grid(json.loads(root.read(root.grid)), config)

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

def test_init_without_an_answer(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    mock_workspace.write(mock_workspace.config, 'existing')

    result = run_cli('init')
    assert result.error('No input to answer') and 'interrupted' not in result.stderr, result.stderr
    assert mock_workspace.read(mock_workspace.config) == 'existing'

def test_init_says_what_to_do_next(run_cli: helpers.CLIFixture):
    result = run_cli('init')
    assert result.zero(), result.stderr

    assert all(part in result.stderr for part in ('Next: ', 'tmt train start model.json', 'data/dev/', 'data/cola/dev.tsv'))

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
@pytest.mark.parametrize(
    'name', ['', '.', '..', '../x', '/absolute', 'nested/name', 'nested\\name', 'a\nb', 'a\x1bb', 'n' * 201],
    ids = ['empty', 'dot', 'dots', 'parent', 'absolute', 'slash', 'backslash', 'newline', 'escape', 'long']
)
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
    monkeypatch.setattr(sweep, 'sweep', forbid_call)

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

    return record_call_helper(runtime, 'TrainingRun', SimpleNamespace(run = lambda: None, eval_bpb = None))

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

## results ##

def test_train_and_bench_print_scores(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    def score(path: str) -> str: return f'Eval bpb: {json.loads(base_workspace.read(path).splitlines()[-1])['full']['bpb']:.4f}'

    start = run_cli(*TRAIN_START, '--run', 'r', '--steps', '2')
    assert start.zero(), start.stderr
    assert f'{score('runs/r/manifest/model/eval.jsonl')} at opt step 2' in start.stderr

    resumed = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1')
    assert f'{score('runs/r/manifest/model/eval.jsonl')} at opt step 3' in resumed.stderr

    result = run_cli(
        'bench', 'eval', 'runs/r/model.safetensors', 'score.json', '--data', 'eval.bin', '--window', '1', '--window', '2'
    )
    assert result.zero() and result.stdout == '', result.stderr

    written = json.loads(base_workspace.read('score.json'))
    assert f'Eval bpb: {written['full']['bpb']:.4f}' in result.stderr
    assert all(f'{row['window']} = {row['bpb']:.4f}' in result.stderr for row in written['windows'])

    # bench bench scores its own sentences, not the eval data
    base_workspace.write('cola.tsv', COLA * 2)
    result = run_cli('bench', 'bench', 'runs/r/model.safetensors', 'bench.json', '11', '--data', 'cola.tsv')
    assert result.zero(), result.stderr

    score = json.loads(base_workspace.read('bench.json'))['bpb']['full']['bpb']
    assert f'Built-in sentence bpb: {score:.4f}' in result.stderr and 'Eval bpb' not in result.stderr

@pytest.mark.parametrize(('argv', 'fragment'), [
    (('check', 'model.json', '--set', 'modules.loss=nope'), 'for config.modules.loss'),
    (('check', 'model.json', '--set', 'modules.block=["nope"]'), 'for config.modules.block'),
    (('check', 'model.safetensors'), 'model.safetensors is a checkpoint'),
    (('train', 'start', 'model.safetensors', '1', '--data', 'train.bin', '--eval-data', 'eval.bin'), 'is a checkpoint'),
    (('sweep', 'model.safetensors', 'model.json', 'out', '1', '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'), 'where a grid JSON'),
    (('check', 'model.json', '--bpe', 'model.safetensors'), 'where a BPE tokenizer JSON'),
], ids = ['loss', 'block', 'check-checkpoint', 'train-checkpoint', 'grid-checkpoint', 'bpe-checkpoint'])
def test_dead_ends_say_what_to_do(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture,
    argv: helpers.CLIArgs, fragment: str
):
    result = run_cli(*argv)

    assert result.notraceback(), result.stderr
    assert fragment in no_panel(result.stderr)

def test_messages_escape_control_characters(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    typed = '\x1b]0;title\x07'

    error = run_cli('train', 'start', 'model.json', '1', '--data', f'none{typed}')
    assert error.error('none\\x1b]0;title\\x07') and '\x1b' not in error.stderr, error.stderr

    assert run_cli(*TRAIN_START, '--run', 'r', '--steps', '1', '--sample', f'a{typed}', '1', '2').zero()
    echoed = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1')

    assert echoed.zero() and 'a\\x1b]0;title\\x07' in echoed.stderr, echoed.stderr
    assert '\x1b' not in echoed.stderr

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
    manifest.write('manifest.json', json.dumps({'run': {'status': 'complete'}, 'training': {'seed': 5, 'init_seed': 17}, 'progress': {'completed': 23}}))
    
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

    with pytest.raises(TMTError, match = 'manifest.json') as error: runtime.inspect(checkpoint)
    assert error.value.__cause__ is None  # no traceback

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

@pytest.mark.parametrize(('command', 'kept'), [
    (('bench', 'eval', '{}', 'eval.bin', '--data', 'eval.*'), 'eval.bin'),
    (('bench', 'bench', '{}', 'cola.tsv', '11', '--data', './cola.tsv'), 'cola.tsv'),
    (('generate', '{}', 'train.bin', 'x', '11'), 'train.bin'),
    (('generate', '{}', 'eval.bin', 'x', '11'), 'eval.bin'),
    (('bench', 'eval', '{}', 'train.bin', '--data', 'eval.*'), 'train.bin'),
    (('bench', 'bench', '{}', 'train.bin', '11', '--data', 'cola.tsv'), 'train.bin'),
], ids = ['eval', 'cola', 'trained-on', 'evaluated-on', 'eval-over-training', 'bench-over-training'])
def test_output_existing_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    command: helpers.CLIArgs, kept: str
):
    assert run_cli(*TRAIN_START, '--run', 'r', '--steps', '1').zero()
    base_workspace.write('cola.tsv', COLA * 2)
    before = base_workspace.read(kept, binary = True)

    result = run_cli(*(str(base_workspace.get('runs/r/model.safetensors')) if part == '{}' else part for part in command))
    assert result.error('is a data file, which would be overwritten'), result.stderr

    assert base_workspace.read(kept, binary = True) == before

@pytest.mark.parametrize('command', [
    ('bench', 'eval', 'runs/r/model.safetensors', 'copy.bin', '--data', 'eval.bin'),
    ('bench', 'bench', 'runs/r/model.safetensors', 'copy.bin', '11', '--data', 'cola.tsv'),
    ('generate', 'runs/r/model.safetensors', 'copy.bin', 'x', '11'),
], ids = ['eval', 'bench', 'generate'])
def test_output_keeps_a_copy_of_the_training_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, command: helpers.CLIArgs
):
    assert run_cli(*TRAIN_START, '--run', 'r', '--steps', '1').zero()

    # as in a moved or copied workspace, where the record names none of the files by path
    base_workspace.write('copy.bin', base_workspace.read('train.bin', binary = True))

    result = run_cli(*command)
    assert result.error('holds the same bytes as a data file of the checkpoint'), result.stderr
    assert base_workspace.read('copy.bin', binary = True) == b'abcd'

def test_generate_damaged_manifest_guards_an_existing_output(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture
):
    assert run_cli(*TRAIN_START, '--run', 'r', '--steps', '1').zero()
    base_workspace.write('runs/r/manifest/model/manifest.json', '{')
    base_workspace.write('old.txt', 'old')
    generate = ('generate', 'runs/r/model.safetensors')

    result = run_cli(*generate, 'old.txt', 'x', '11', '--length', '1')
    assert result.notraceback() and 'manifest.json' in no_panel(result.stderr), result.stderr
    assert base_workspace.read('old.txt') == 'old'

    # nothing can be lost by writing a new file, so that does not need the manifest
    assert run_cli(*generate, 'new.txt', 'x', '11', '--length', '1').zero()

@pytest.mark.parametrize('command', [
    ('bench', 'eval', '{}', '-', '--data', 'eval.bin'),
    ('bench', 'bench', '{}', '-', '11'),
    ('tokenizer', 'convert', 'huggingface', 'eval.bin', '-'),
], ids = ['eval', 'bench', 'convert'])
def test_output_dash_is_not_a_file(
    base_workspace: helpers.MockWorkspace, checkpoint: Path, run_cli: helpers.CLIFixture, command: helpers.CLIArgs
):
    result = run_cli(*(str(checkpoint) if part == '{}' else part for part in command))
    assert result.error('which only generate writes to'), result.stderr

    assert not base_workspace.exists('-')

@pytest.mark.parametrize('command', [
    ('bench', 'eval', '{}', 'locked/score.json', '--data', 'eval.bin'),
    ('bench', 'bench', '{}', 'locked/score.json', '11'),
    ('generate', '{}', 'locked/out.bin', 'x', '11'),
], ids = ['eval', 'bench', 'generate'])
def test_output_unwritable_folder(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)
    base_workspace.mkdir('locked')
    base_workspace.get('locked').chmod(0o500)

    try: result = run_cli(*(str(checkpoint) if part == '{}' else part for part in command))
    finally: base_workspace.get('locked').chmod(0o700)

    assert result.error('unwritable output directory'), result.stderr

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

    held = {'tp': 1, 'tn': 1, 'fp': 0, 'fn': 0, 'mcc': 100.0}
    scores = {'bpb': {'full': {'bpb': 1.0}, 'windows': [{'window': 8, 'bpb': 2.5}]}, 'cola': [{'held': held}]}
    calls = record_call_helper(benchmark, 'benchmark', scores)

    result = run_cli('bench', 'bench', str(checkpoint), base_workspace.score, '7', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = calls
    assert callable(kwargs.pop('callback'))
    assert (args[1:], kwargs) == (expected, {})
    written = json.loads(base_workspace.read(base_workspace.score))
    source = written.pop('source')

    assert written == scores
    assert all(score in result.stderr for score in ('1.0000', '8 = 2.5000', '100.00 (from -100 to 100'))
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
    monkeypatch.setattr(sweep, stage, interrupt)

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

def test_runs_json_says_what_the_table_marks(
    trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    class Changed(TMT0Block): pass
    with monkeypatch.context() as patch:
        patch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))
        start_run(run_cli, 'c', '12')

    a, b, c = json.loads(run_cli('runs', '--baseline', 'runs/a', '--format', 'json').stdout)

    # b scored another byte budget, c ran other block code
    assert [(row['baseline'], row['eval_comparable'], row['code_changed']) for row in (a, b, c)] == [
        (True, True, []), (False, False, []), (False, True, ['tmt0'])
    ]
    assert (a['vs_base'], b['vs_base']) == (0, None)
    assert c['vs_base'] == pytest.approx(c['eval_bpb'] - a['eval_bpb']) and c['vs_base'] != 0
    assert [row['dev_comparable'] for row in (a, b, c)] == [None] * 3

    # against the run with other code, the others are the ones that changed
    against = json.loads(run_cli('runs', '--baseline', 'runs/c', '--format', 'json').stdout)
    assert [row['code_changed'] for row in against] == [['tmt0'], ['tmt0'], []]

    plain = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert [(row['baseline'], row['vs_base']) for row in plain] == [(False, None)] * 3

def test_runs_ranks_and_marks_scores_on_other_data_apart(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    now = {}
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': now['bpb'], 'scored_bytes': 3}})
    base_workspace.write('other.bin', b'mnop')

    for name, data, now['bpb'] in (('a', 'eval.bin', 5.0), ('b', 'other.bin', 1.0)):
        start_run(run_cli, name, '11', '--eval-data', data)

    def listed(*args: str) -> list[tuple[str, ...]]:
        result = run_cli('runs', *args, '--format', 'markdown')
        assert result.zero(), result.stderr

        header, _, *rows = [[cell.strip() for cell in line.split('|')] for line in result.stdout.splitlines() if line.startswith('|')]
        columns = [header.index(name) for name in ('run', 'eval bpb', 'best', 'dev bpb') if name in header]
        return [tuple(row[column] for column in columns) for row in rows]

    # one run on each, so which data the rest are held to is a tie, which the order of the rows must not decide
    expected = [('runs/a', '5.0000', '5.0000'), ('runs/b', '1.0000 *', '1.0000 *')]
    for flags in ((), ('--sort', 'bpb'), ('--sort', 'best'), ('--sort', 'bpb', '--by-seed')):
        assert listed(*flags) == expected, flags

    assert listed('--sort', 'bpb', '--baseline', 'runs/b') == [('runs/b', '1.0000', '1.0000'), ('runs/a', '5.0000 *', '5.0000 *')]

    for output, data, now['bpb'] in (('out', 'dev.bin', 5.0), ('z', 'other.bin', 1.0)):
        result = run_cli(*SWEEP[:3], output, *SWEEP[4:-1], data)
        assert result.zero(), result.stderr

    rows = listed('out', 'z', '--sort', 'dev')
    assert [(row[0].split('/')[0], row[-1]) for row in rows] == [('out', '5.0000')] * 2 + [('z', '1.0000 *')] * 2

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

def change_json(workspace: helpers.MockWorkspace, path: str, change: Callable[[dict], object]) -> None:
    record = json.loads(workspace.read(path))
    change(record)
    workspace.write(path, json.dumps(record))

def change_log(workspace: helpers.MockWorkspace, path: str, key: str, value: object) -> None:
    rows = [{**json.loads(line), key: value} for line in workspace.read(path).splitlines()]
    workspace.write(path, ''.join(json.dumps(row) + '\n' for row in rows))

# a value of the wrong type, in the manifest or in a log, that the listing uses somewhere
@pytest.mark.parametrize(('file', 'key', 'value'), [
    ('manifest', 'param_count', 'many'),
    ('manifest', 'run.status', None),
    ('manifest', 'progress.opt.current', '60'),
    ('manifest', 'progress.opt.current', 10 ** 30),
    ('manifest', 'environment.sources.tmt0', [1]),
    ('eval.jsonl', 'full', {'bpb': 'abc'}),
    ('eval.jsonl', 'data', [1]),
    ('eval.jsonl', 'opt_step', '1'),
    ('loss.jsonl', 'loss_mean', 'x'),
    ('loss.jsonl', 'updates_per_sec', 10 ** 400),
    ('samples.jsonl', 'path', 5),
    ('samples.jsonl', 'path', 'a\0b'),
    ('samples.jsonl', 'opt_step', '\x1b]0;x\x07')
])
def test_runs_marks_only_the_run_with_a_wrong_type_unreadable(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, file: str, key: str, value: object
):
    for name in ('a', 'b'): start_run(run_cli, name, '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    folder = 'runs/a/manifest/model'

    if file == 'manifest':
        def change(record: dict) -> None:
            *parents, last = key.split('.')
            for parent in parents: record = record[parent]
            record[last] = value

        change_json(base_workspace, f'{folder}/manifest.json', change)

    else: change_log(base_workspace, f'{folder}/{file}', key, value)

    for flags in (('--sort', 'step'), ('--sort', 'speed'), ('--by-seed', ), ('--curve', '--samples'), ('--baseline', 'runs/b')):
        result = run_cli('runs', *flags, '--format', 'markdown')
        assert result.zero(), (result.stderr, result.stdout)

    result = run_cli('runs', '--format', 'json', '--curve', '--samples')
    assert result.zero(), result.stderr
    assert [(row['run'], row['status']) for row in json.loads(result.stdout)] == [('runs/a', 'unreadable'), ('runs/b', 'complete')]

@pytest.mark.parametrize('case', ['outside', 'parent', 'link'])
def test_runs_prints_samples_only_from_the_run(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, case: str
):
    start_run(run_cli, 'a', '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    base_workspace.write('secret', 'PRIVATE')
    folder = base_workspace.resolve('runs/a/manifest/model')

    match case:
        case 'outside': path = base_workspace.resolve('secret')
        case 'parent':  # its parent is named '..', which would step out of the samples folder
            (folder / 'secret').write_text('PRIVATE')
            path = Path('x') / '..' / 'secret'
        case 'link':
            path = folder / 'samples' / 'x' / 'step.bin'
            path.parent.mkdir()
            path.symlink_to(base_workspace.resolve('secret'))

    change_log(base_workspace, 'runs/a/manifest/model/samples.jsonl', 'path', str(path))

    for layout in ('markdown', 'json'):
        result = run_cli('runs', '--samples', '--format', layout)
        assert result.zero(), result.stderr
        assert 'PRIVATE' not in result.stdout

@pytest.mark.parametrize(('change', 'warned'), [
    (lambda record: record['data'].pop('dev'), True),
    (lambda record: record['environment'].update(data = [1]), True),
    (lambda record: record.pop('environment'), False)
], ids = ['missing', 'type', 'no-hashes'])
def test_runs_survives_a_damaged_sweep_record(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict], object], warned: bool
):
    assert run_cli(*SWEEP).zero()
    change_json(base_workspace, 'out/sweep.json', change)

    reads = []
    original = files.read_json
    monkeypatch.setattr(files, 'read_json', lambda path: reads.append(Path(path).name) or original(path))

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr
    assert [(row['status'], row['dev_bpb']) for row in json.loads(result.stdout)] == [('complete', None)] * 2
    assert ('damaged' in result.stderr) is warned
    assert reads.count('sweep.json') == 1  # once for the sweep, not once for each candidate

def test_runs_leaves_out_a_damaged_sweep_result_alone(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    assert run_cli(*SWEEP).zero()
    first, second = map(json.loads, base_workspace.read('out/results.jsonl').splitlines())
    base_workspace.write('out/results.jsonl', json.dumps({**first, 'eval': 5}) + '\n' + json.dumps(second) + '\n')

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr
    assert [(row['status'], row['dev_bpb'] is None) for row in json.loads(result.stdout)] == [('complete', True), ('complete', False)]
    assert '1 damaged row' in result.stderr

def test_runs_hides_the_dev_score_of_a_candidate_trained_further(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    assert run_cli(*SWEEP).zero()
    result = run_cli('train', 'resume', 'out/model_0001/model_0001.safetensors', '7', '--steps', '1')
    assert result.zero(), result.stderr

    rows = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert [(row['step'], row['dev_bpb'] is None) for row in rows] == [(2, True), (1, False)]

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

    base_workspace.write('dev.bin', b'mnop')
    result = run_cli(*SWEEP[:3], 'third', *SWEEP[4:])
    assert result.zero(), result.stderr

    rows = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert {row['run']: row['dev_comparable'] for row in rows} == {
        name: not name.startswith('third') for name in (row['run'] for row in rows)
    }

def test_runs_leaves_out_scores_that_do_not_name_their_data(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    log = 'runs/a/manifest/model/eval.jsonl'
    rows = [json.loads(line) for line in trained_runs.read(log).splitlines()]
    trained_runs.write(log, ''.join(json.dumps({key: row[key] for key in row if key != 'data'}) + '\n' for row in rows))

    old, new = json.loads(run_cli('runs', '--format', 'json').stdout)

    assert (old['status'], old['eval_bpb'], old['best_bpb']) == ('complete', None, None)
    assert new['eval_bpb'] is not None

def test_runs_and_inspect_point_from_a_kept_best_to_its_run(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    start_run(run_cli, 'r', '11', '--keep-best', '--intervals', '1', '1', '1', '9')
    main, best = 'runs/r/model.safetensors', 'runs/r/model.best.safetensors'
    record = json.loads(base_workspace.read('runs/r/manifest/model/best.json'))

    def inspected() -> dict:
        result = run_cli('train', 'inspect', best)
        assert result.zero(), result.stderr
        summary = json.loads(result.stdout)
        assert summary['run'] is None
        return summary['kept_best_of']

    result = run_cli('runs', best)
    assert result.zero() and result.stdout == '', result.stderr
    note = f'{best} is the best checkpoint kept by {main}: eval bpb {record['bpb']:.4f} at opt step {record['opt_step']}'
    assert note in result.stderr and 'No runs found' not in result.stderr
    assert inspected() == {'checkpoint': main, 'bpb': record['bpb'], 'opt_step': record['opt_step']}
    assert run_cli('runs', '--baseline', best).error(f'kept by {main}')

    # nor with one holding a number no score can be
    change_json(base_workspace, 'runs/r/manifest/model/best.json', lambda record: record.update(bpb = 10 ** 400))
    result = run_cli('runs', best)
    assert result.zero() and 'bpb' not in result.stderr and main in result.stderr, result.stderr
    assert run_cli('train', 'resume', main, '11', '--steps', '1').error('best.json bpb')
    assert [row['status'] for row in json.loads(run_cli('runs', '--format', 'json').stdout)] == ['complete']

    # without a record that describes the file, no score is claimed for it
    base_workspace.unlink('runs/r/manifest/model/best.json')
    result = run_cli('runs', best)
    assert result.zero() and 'bpb' not in result.stderr and main in result.stderr, result.stderr
    assert inspected() == {'checkpoint': main, 'bpb': None, 'opt_step': None}

def test_runs_keeps_a_name_with_control_characters_on_its_row(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    # tmt refuses such a name, so this folder was renamed by hand
    start_run(run_cli, 'ab', '11')
    base_workspace.get('runs/ab').rename(base_workspace.get('runs/a\nb\x1b'))

    result = run_cli('runs', '--format', 'markdown', '--curve')
    _, _, row, *_ = result.stdout.splitlines()
    assert row.startswith('| runs/a\\nb\\x1b |') and row.endswith('|')
    assert '\nruns/a\\nb\\x1b\n' in result.stdout and '\x1b' not in result.stdout

@pytest.mark.parametrize(('value', 'text'), [
    (1e-05, '1e-05'), (4e-05, '4e-05'), (0.00104, '0.00104'), (0.01, '0.0100'), (0.0, '0.0000'),
    (8.04567, '8.0457'), (1e30, '1e+30')
])
def test_table_floats_stay_apart(value: float, text: str):
    from tmt.cli import view

    assert view.cell(value) == text

def test_runs_prints_names_and_samples_as_written(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    name = '[b]a|b'  # markup to rich, and a column break to markdown
    start_run(run_cli, name, '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    max(base_workspace.get(f'runs/{name}/manifest/model/samples').rglob('*.bin')).write_bytes(b'a\x1b[2J')

    result = run_cli('runs', '--samples')
    assert result.zero(), result.stderr
    assert 'a\\x1b[2J' in result.stdout and '\x1b' not in result.stdout

    assert f'runs/{name} ' in run_cli('runs').stdout
    assert '\n| runs/[b]a\\|b |' in run_cli('runs', '--format', 'markdown').stdout

def test_runs_reports_and_ranks_by_the_right_scores(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    scores = iter([2.0, math.nan, 3.0, 4.0, math.nan, 5.0, 6.0, 7.0])
    monkeypatch.setattr(runtime.benchmark, 'bpb_score', lambda *args, **kwargs: {'full': {'bpb': next(scores)}})

    # each run scores twice, and the last one then loses its scores
    for name, speed in zip('abcd', (1, 3, 2, 4)):
        start_run(run_cli, name, '11', '--intervals', '9', '9', '1', '9')
        change_log(base_workspace, f'runs/{name}/manifest/model/loss.jsonl', 'updates_per_sec', speed)
    base_workspace.unlink('runs/d/manifest/model/eval.jsonl')

    def listed(*args: str) -> list[tuple[str, float | None, float | None]]:
        result = run_cli('runs', '--format', 'json', *args)
        assert result.zero(), result.stderr
        return [(row['run'], row['eval_bpb'], row['best_bpb']) for row in json.loads(result.stdout)]

    # a diverged score is no number, so it is neither zero nor the best
    assert listed('--sort', 'bpb') == [('runs/b', 4.0, 3.0), ('runs/c', 5.0, 5.0), ('runs/a', None, 2.0), ('runs/d', None, None)]
    assert [name for name, *_ in listed('--sort', 'speed')] == ['runs/d', 'runs/b', 'runs/c', 'runs/a']
    assert ('runs/d', None, None) in listed('--by-seed')

@pytest.fixture
def narrow(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    from rich.console import Console
    from tmt.cli import view

    return lambda width: monkeypatch.setattr(view, 'stdout', lambda: Console(soft_wrap = True, width = width))

# the last has no room for the run name beside another column
@pytest.mark.parametrize(('width', 'name'), [(80, 'c'), (44, 'c'), (44, 'a-name-as-long-as-timestamped-ones')])
def test_runs_table_never_splits_a_name_or_a_number(
    trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture, narrow: Callable[[int], None],
    width: int, name: str
):
    start_run(run_cli, name, '123456789', '--set', 'core.dim=8', '--set', 'custom.tmt0.spread=8')
    args = ('runs', '--baseline', 'runs/a')

    markdown = run_cli(*args, '--format', 'markdown').stdout
    cells = {cell.strip() for line in markdown.splitlines() if line.startswith('| ') for cell in line.split('|')[1:-1]} - {'---'}
    assert {'custom.tmt0.spread', '123456789', f'runs/{name}'} <= cells

    narrow(width)
    result = run_cli(*args)
    assert result.zero(), result.stderr
    lines = [line for line in result.stdout.splitlines() if not line.startswith('* ')]

    assert max(map(len, lines)) <= width
    assert [cell for cell in cells if not any(cell in line for line in lines)] == []

def test_table_moves_the_least_telling_columns_to_a_later_part(narrow: Callable[[int], None], capsys: pytest.CaptureFixture):
    from tmt.cli import view

    narrow(44)
    view.table(['run', 'params', 'upd/s', 'core.dim', 'custom.tmt0.spread'], [['runs/a', '17,352,961', '649', '1024', '16']])

    first, _, _, later, _ = capsys.readouterr().out.splitlines()
    assert (first.split(), later.split()) == (['run', 'core.dim', 'custom.tmt0.spread'], ['run', 'params', 'upd/s'])

def test_sweep_plan_table_wraps_sentences_between_words(narrow: Callable[[int], None], capsys: pytest.CaptureFixture):
    from tmt.cli import view

    settings = 'core.dim=512, custom.tmt0.spread=16, hparams.opt.rate=0.001'
    error = 'FAIL: something went badly wrong while the block was building its weights'

    narrow(60)
    view.table(['#', 'settings', 'params', 'preflight'], [['1', settings, '4,482,305', error]])
    output = capsys.readouterr().out

    assert max(map(len, output.splitlines())) <= 60
    assert set(f'{settings} {error} 4,482,305'.split()) <= set(output.split())

def test_runs_follows_symlinked_folders(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    trained_runs.get('runs').rename(trained_runs.get('store'))
    trained_runs.symlink('runs', 'store')
    trained_runs.symlink('store/loop', 'store')  # a link back up is walked once
    trained_runs.mkdir('cwd')
    trained_runs.symlink('cwd/runs', 'store')

    def listed(path: str) -> list[str]:
        result = run_cli('runs', path, '--format', 'json')
        assert result.zero(), result.stderr
        return [row['run'] for row in json.loads(result.stdout)]

    assert listed('cwd') == ['cwd/runs/a', 'cwd/runs/b']
    assert len(listed('.')) == 2  # found under several names, listed once
    assert len(list(report.manifest_folders(trained_runs.get('store')))) == 2  # not once for every turn of the loop

def test_runs_names_a_run_by_its_folder_rather_than_a_link_to_it(
    trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    trained_runs.symlink('latest', 'runs/a')  # sorts before the folder it points to

    rows = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert [row['run'] for row in rows] == ['runs/a', 'runs/b']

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

def start_run(run_cli: helpers.CLIFixture, name: str, seed: str, *extra: str) -> helpers.CLIResult:
    result = run_cli(
        'train', 'start', 'model.json', seed, '--run', name, '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2', *extra
    )
    assert result.zero(), result.stderr

    return result

def test_runs_by_seed(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    trained_runs.write('copy.bin', trained_runs.read('train.bin', binary = True))

    start_run(run_cli, 'c', '12', '--data', 'copy.bin')  # the same training data somewhere else
    start_run(run_cli, 'd', '11')                        # run a again

    scores = {row['run']: row['eval_bpb'] for row in json.loads(run_cli('runs', '--format', 'json').stdout)}
    merged, alone = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)

    assert (merged['run'], merged['seeds'], alone['run'], alone['seeds']) == ('runs/a +2', 2, 'runs/b', 1)

    once, other = statistics.fmean((scores['runs/a'], scores['runs/d'])), scores['runs/c']
    assert merged['eval_bpb'] == pytest.approx((once + other) / 2)
    assert merged['spread']['bpb'] == pytest.approx(abs(once - other) / math.sqrt(2))
    assert 'seed' not in merged['settings'] and alone['spread'] == {}

@pytest.mark.parametrize('change', [
    'data', 'history', 'split', 'code', 'tokenizer', 'eval', 'status', 'no-tokenizer', 'no-init-seed', 'no-lineage'
])
def test_runs_by_seed_keeps_other_runs_apart(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    change: str
):
    for name, pair in (('a', [97, 98]), ('b', [99, 100])): base_workspace.write(f'{name}.json', json.dumps({'merges': [pair]}))
    bpe = lambda name: ('--bpe', f'{name}.json') if change == 'tokenizer' else ()
    base_workspace.write('other.bin', b'mnop')

    if change == 'history':  # both reach step 2 and end on the same data, but one began on other data
        start_run(run_cli, 'a', '11', '--data', 'other.bin', '--steps', '1')
        result = run_cli('train', 'resume', 'runs/a/model.safetensors', '11', '--steps', '1', '--data', 'train.bin')
        assert result.zero(), result.stderr

    elif change == 'split':  # the resume starts the data again, so this is not two steps in one go
        start_run(run_cli, 'a', '11', '--steps', '1')
        result = run_cli('train', 'resume', 'runs/a/model.safetensors', '11', '--steps', '1')
        assert result.zero(), result.stderr

    else: start_run(run_cli, 'a', '11', *bpe('a'))

    if change == 'data': base_workspace.write('train.bin', b'dcba')
    if change == 'code':
        class Changed(TMT0Block): pass
        monkeypatch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))

    start_run(run_cli, 'b', '12', *bpe('b'), *(('--eval-data', 'other.bin') if change == 'eval' else ()))

    for name in ('a', 'b'):
        manifest = f'runs/{name}/manifest/model/manifest.json'
        record = json.loads(base_workspace.read(manifest))

        # manifests of older versions cannot show that two runs are repeats
        if change == 'no-tokenizer': del record['tokenizer']
        if change == 'no-init-seed': del record['training']['init_seed']
        if change == 'no-lineage': del record['training']['lineage']
        if change == 'status' and name == 'b': record['run']['status'] = 'interrupted'

        base_workspace.write(manifest, json.dumps(record))

    result = run_cli('runs', '--by-seed', '--format', 'json')
    assert result.zero(), result.stderr

    rows = [(row['run'], row['status'], row['seeds']) for row in json.loads(result.stdout)]
    assert rows == [('runs/a', 'complete', 1), ('runs/b', 'interrupted' if change == 'status' else 'complete', 1)]

def test_runs_by_seed_keeps_other_dev_data_apart(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('other.bin', b'mnop')

    for output, data in (('out', 'dev.bin'), ('other', 'other.bin')):
        result = run_cli(*SWEEP[:3], output, *SWEEP[4:-1], data)
        assert result.zero(), result.stderr

    rows = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert [row['seeds'] for row in rows] == [2, 2]

def test_runs_by_seed_counts_every_merged_run_towards_the_usual_code(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    class Changed(TMT0Block): pass

    with monkeypatch.context() as patch:
        patch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))
        start_run(run_cli, 'a', '11')

    for name, seed in (('b', '12'), ('c', '13')): start_run(run_cli, name, seed)

    header, _, *rows = run_cli('runs', '--by-seed', '--format', 'markdown').stdout.splitlines()
    column = [cell.strip() for cell in header.split('|')].index('code changed')

    assert {row.split('|')[1].strip(): row.split('|')[column].strip() for row in rows} == {'runs/a': 'tmt0', 'runs/b +1': '-'}

def test_runs_by_seed_ignores_the_order_a_seed_reads_files_in(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    base_workspace.write('train2.bin', b'mnop')
    for seed in ('11', '12', '13', '14'): start_run(run_cli, f's{seed}', seed, '--data', 'train*.bin')

    row, = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert row['seeds'] == 4

def test_train_resume_keeps_the_initial_seed(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    start_run(run_cli, 'a', '11', '--keep-best')

    def seeds(*paths: str) -> list[int | None]:
        return [row['settings']['seed'] for row in json.loads(run_cli('runs', *paths, '--format', 'json').stdout)]

    for path, seed in (('runs/a/model.safetensors', '5'), ('runs/a/model.best.safetensors', '6')):
        result = run_cli('train', 'resume', path, seed, '--steps', '1')
        assert result.zero(), result.stderr

    assert seeds() == [11, 11]
    assert json.loads(run_cli('train', 'inspect', 'runs/a/model.safetensors').stdout)['run']['seed'] == 11

    # a damaged manifest that nothing is taken from does not stop a resume, but the seed is lost with it
    base_workspace.write('runs/a/manifest/model/manifest.json', '{')
    result = run_cli(
        'train', 'resume', 'runs/a/model.safetensors', '7', '--steps', '1', '--data', 'train.bin', '--eval-data', 'eval.bin',
        '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '1', '--length', '4', '--no-keep-best'
    )
    assert result.zero(), result.stderr
    assert seeds('runs/a/model.safetensors') == [None]

def test_runs_by_seed_groups_time_limited_runs_by_what_was_asked(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    def start(name: str, seed: str, step_seconds: int, *extra: str) -> str:
        # each reading of the clock moves it on, so every step measures this long
        clock = itertools.count(step = step_seconds)
        monkeypatch.setattr(runtime, 'time', SimpleNamespace(perf_counter = lambda: next(clock)))

        return start_run(run_cli, name, seed, *extra).stderr

    limited = ('--steps', '100', '--time-limit', '3')
    assert 'Training stopped at the time limit after 3 of 100 steps' in start('a', '11', 1, *limited)
    assert 'Training stopped at the time limit after 1 of 100 steps' in start('b', '12', 3, *limited)
    assert 'Training for 3 steps complete' in start('c', '13', 1, '--steps', '3', '--time-limit', '100')

    merged, other = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert (merged['run'], merged['seeds'], merged['step']) == ('runs/a +1', 2, 2)
    assert (other['run'], other['seeds'], other['step']) == ('runs/c', 1, 3)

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
    means = [float(mean) for mean in re.findall(r'= ([\d.]+)', by_dim)]
    assert means == sorted(means)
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
    axes = sweep.validate_grid(grid, mock.config)
    assert (axes[('core', 'dim')], axes[('custom', 'tmt0', 'spread')]) == ([4, 8], [4, 2])

    faster = mock.override({'hparams.opt.rate': 0.1})
    base_workspace.write('faster.json', json.dumps(faster.config.dump()))

    # hparams are listed once the configs differ in them
    grid = json.loads(run_cli('config', 'grid', 'model.json', 'faster.json').stdout)
    assert grid['hparams']['opt']['rate'] == [mock.config.hparams.opt.rate, 0.1]

    assert run_cli('config', 'grid', 'model.json', '--seed', '-1').error('--seed')

def test_config_grid_without_seeds(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli('config', 'grid', 'model.json')
    assert result.zero(), result.stderr

    assert result.stderr == '1 config -> 1 combination\n'

## check ##

class DeadWeight(TMT0Block):
    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.unused = nn.Linear(config.core.dim, config.core.dim)

class NaNOutput(TMT0Block):
    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x * mx.nan, states, saved)

class FadesTrace(TMT0Block):
    def commit(self, states, traces):
        super().commit(states, traces)
        if not traces: self.decaytrace = self.decaytrace * 0.5

class CallCounter(TMT0Block):
    '''Keeps state outside its fields, which a snapshot cannot hold.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self._calls = [0]

    def reset(self) -> None:
        super().reset()
        self._calls[0] = 0

    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        self._calls[0] += 1
        return FwdOutput(x + 0.01 * self._calls[0], states, saved)

class StaleTraces(TMT0Block):
    def restore(self, fields):
        for name in self.statefields: setattr(self, name, fields[name])

class UnsavedOrder(TMT0Block):
    '''Draws an order at construction and leaves it out of the checkpoint.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self._order = random.sample(range(config.core.dim), config.core.dim)

    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x[mx.array(self._order)], states, saved)

class UnsavedCount(TMT0Block):
    '''Halves a gradient on its second training step, by a count that is not saved.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self._steps = [0]

    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        self._steps[0] += 1
        if self._steps[0] == 2: output.grads['decay'] = output.grads['decay'] / 2
        return output

class NaNGradient(TMT0Block):
    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.side = nn.Linear(config.core.dim, 1, bias = False)

    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        output.grads['side']['weight'] = output.grads['side']['weight'] + mx.nan
        return output

class NoisyGradient(TMT0Block):
    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        output.grads['decay'] = output.grads['decay'] + mx.random.normal(output.grads['decay'].shape) * random.random()
        return output

class UnsetMarkers(TMT0Block):
    '''Marks a state and a trace it has not set with NaN.'''

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        self.unset = self.never = mx.array(mx.nan)
        self.freeze(keys = ['unset', 'never'], recurse = False)

    @property
    def statefields(self): return (*super().statefields, 'unset')

    @property
    def tracefields(self): return (*super().tracefields, 'never')

    def reset(self) -> None:
        super().reset()
        self.unset = self.never = mx.array(mx.nan)

    def __call__(self, inputs, probe):
        x, states, saved = super().__call__(inputs, probe)
        return FwdOutput(x, {**states, 'unset': self.unset}, saved)

    def grads(self, inputs, grads, probegrad):
        output = super().grads(inputs, grads, probegrad)
        output.traces['never'] = self.never
        return output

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

@pytest.mark.parametrize('block', [NoisyGradient, UnsetMarkers], ids = ['noisy', 'nan-marker'])
def test_check_accepts_sound_blocks(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    block: type[Block]
):
    monkeypatch.setitem(BLOCKS, 'sound', Entry(block, ''))

    result = run_cli('check', 'model.json', '--set', 'modules.block=["sound"]', '--steps', '2')
    assert result.zero(), result.stdout

@pytest.mark.parametrize(('block', 'message'), [
    (DeadWeight, 'no gradient: blocks.0.unused.bias, blocks.0.unused.weight'),
    (NaNOutput, 'training: Loss is nan'),
    (NarrowOutput, "training: Block 'broken' (layer 0): "),
    (Forgetful, 'reset: Output after reset depends on what came before it'),
    (NaNGradient, 'training: Gradient of blocks.0.side.weight is not finite'),
    (FadesTrace, 'frozen step: A frozen step changed blocks.0.decaytrace'),
    (CallCounter, 'snapshot/restore: Output after restoring a snapshot differs'),
    (StaleTraces, 'snapshot/restore: Restoring a snapshot does not bring back blocks.0.decaytrace'),
    (StaleTraces, 'checkpoint round trip: '),  # its loaded traces do not match the slots it looks them up by
    (UnsavedOrder, 'checkpoint round trip: Output differs after saving and loading'),
    (UnsavedCount, 'checkpoint round trip: Training after loading leaves different parameters.'),
], ids = [
    'dead-weight', 'nan', 'shape', 'reset', 'nan-gradient', 'frozen-trace', 'hidden-state', 'stale-restore',
    'stale-load', 'unsaved-construction', 'unsaved-training'
])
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
    monkeypatch.setitem(BLOCKS, 'broken', Entry(NarrowOutput, ''))
    monkeypatch.setitem(BLOCKS, 'nan', Entry(NaNOutput, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['tmt0'], ['broken'], ['nan']]}, 'seed': [11]}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '5', '--dry-run',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )
    assert result.code == 1, result.stderr
    assert 'SEED 5 is unused' in result.stderr

    rows = result.stdout.splitlines()
    assert rows[1].rstrip().endswith('ok') and "FAIL: Block 'broken' (layer 0)" in rows[2]
    assert rows[3].rstrip().endswith('WARN: Loss is nan')
    assert rows[-1] == '1 of 3 candidates failed. Nothing was trained.'
    assert not base_workspace.exists('out')

def test_bpe_reaches_check_and_sweep(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    from tmt.runtime import checkpoint

    base_workspace.write('bpe.json', json.dumps({'merges': [[97, 98]]}))
    bpe = ('--bpe', 'bpe.json')

    def checked(*extra: str) -> int:
        return json.loads(run_cli('check', 'model.json', '--steps', '1', '--format', 'json', *extra).stdout)['params']['total']

    merged = checked(*bpe)
    assert merged > checked()  # the merged token has weights of its own

    result = run_cli(*SWEEP, *bpe, '--dry-run')
    assert result.zero(), result.stderr
    assert f' {merged:,} ' in result.stdout

    result = run_cli(*SWEEP, *bpe)
    assert result.zero(), result.stderr
    loaded = checkpoint.load(base_workspace.get('out/model_0001/model_0001.safetensors')).model
    assert loaded.tokenizer.mergelist() == [(97, 98)]

def test_sweep_preflight_needs_a_target_after_tokenization(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('bpe.json', json.dumps({'merges': [[97, 98]]}))
    base_workspace.write('dev.bin', b'ab')  # one token once merged

    result = run_cli(*SWEEP, '--bpe', 'bpe.json')

    assert result.error('Held-out data has no next-token target after tokenization'), result.stderr
    assert not base_workspace.exists('out')

def test_sweep_time_limit_applies_to_each_candidate(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(*SWEEP, '--steps', '5', '--time-limit', '1e-9')
    assert result.zero(), result.stderr

    assert 'Training 2 candidates, at most 10 training steps' in result.stderr
    assert [json.loads(row)['run']['opt_step'] for row in base_workspace.read('out/results.jsonl').splitlines()] == [1, 1]

def test_sweep_dry_run_of_a_resume(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('grid.json', json.dumps({'core': {'dim': [4, 8]}}))
    assert run_cli(*SWEEP).zero()

    result = run_cli(*SWEEP, '--resume', '--dry-run')
    assert result.zero(), result.stderr

    _, *rows, _ = result.stdout.splitlines()
    assert [(row.split()[1], row.split()[-1]) for row in rows] == [('core.dim=4', 'done'), ('core.dim=8', 'done')]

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

def test_sweep_warns_about_set_on_a_gridded_setting(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('grid.json', json.dumps({'core': {'dim': [4, 8]}}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '5', '--dry-run', '--steps', '7', '--set', 'core.dim=12', '--set', 'core.layers=1',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )
    assert result.zero(), result.stderr

    assert '--set core.dim has no effect' in result.stderr and '--set core.layers' not in result.stderr
    assert '2 candidates passed, 14 training steps to run' in result.stdout

def test_sweep_keep_going_exits_with_failures(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(BLOCKS, 'broken', Entry(NarrowOutput, ''))
    base_workspace.write('grid.json', json.dumps({'modules': {'block': [['broken'], ['tmt0']]}}))

    result = run_cli(
        'sweep', 'grid.json', 'model.json', 'out', '5', '--keep-going', '--steps', '1',
        '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
    )

    assert result.code == 1, result.stderr
    assert 'Sweep finished in' in result.stderr and 'Sweep finished with 1 failed candidate(s)' in result.stderr
    assert result.stdout.splitlines()[-1].endswith('model_0002.safetensors')
