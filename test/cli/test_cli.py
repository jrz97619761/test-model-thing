from __future__ import annotations
import base64
import json
from pathlib import Path

import pytest

import helpers.util as helpers
from helpers.cli import COLA, start_run

from tmt.runtime import runtime, sweep
from tmt.util.base import texts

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

@pytest.mark.parametrize(('format', 'contents', 'message'), [
    ('huggingface', b'{"model": {"type": "WordPiece", "merges": ["a b"]}}', texts.VAL_EQUALITY('HF tokenizer type', 'WordPiece', 'BPE', False)),
    ('huggingface', b'{"model": {"type": "BPE", "merges": []}}', texts.VAL_ITER_NONEMPTY('merges in tokenizer file bad', False)),
    ('tiktoken', b'not valid ranks', texts.TIKTOKEN_INVALID()),
    ('tiktoken', b'\xff\xfe 0\n', texts.FILES_INVALID_UTF8('bad')),
], ids = ['wordpiece', 'empty', 'ranks', 'binary'])
def test_tokenizer_convert_invalid(
    mock_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    format: str, contents: bytes, message: str
):
    mock_workspace.write('bad', contents)

    result = run_cli('tokenizer', 'convert', format, 'bad', 'out.json')
    assert result.fails(message), result.stderr
    assert result.notraceback()

    assert not mock_workspace.exists('out.json')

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

    assert run_cli('config', 'grid', 'model.json', '--seed', '-1').fails(texts.VAL_NUMBER_SEED('--seed', -1))

## inputs, over several commands ##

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
    assert result.fails(texts.VAL_GLOB_NONE(role, f'data/{role}/**'))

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
    base_workspace.mkdir('empty')
    for name in ('a.bin', 'b.bin'): base_workspace.write(f'empty/{name}', b'')

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    monkeypatch.setattr(sweep, 'sweep', forbid_call)

    before = sorted(base_workspace.rglob('*'))

    result = run_cli(*command, *data)
    assert result.fails(texts.VAL_GLOB_EMPTY(role, 'empty/**'))

    assert sorted(base_workspace.rglob('*')) == before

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
    assert result.fails(texts.VAL_NUMBER_SEED('Seed', int(seed)))

    assert not base_workspace.exists('out')

## outputs, over several commands ##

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
    assert result.fails(texts.VAL_PATH_OUTPUT(base_workspace.checkpoint))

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
    assert result.fails(texts.VAL_PATH_PARENT(command[command.index('{}') + 1]))

@pytest.mark.parametrize(('command', 'kept'), [
    (('bench', 'eval', '{}', 'eval.bin', '--data', 'eval.*'), 'eval.bin'),
    (('bench', 'bench', '{}', 'cola.tsv', '11', '--data', './cola.tsv'), 'cola.tsv'),
    (('generate', '{}', 'train.bin', 'x', '11'), 'train.bin'),
], ids = ['eval', 'cola', 'trained-on'])
def test_output_existing_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    command: helpers.CLIArgs, kept: str
):
    start_run(run_cli, 'r', '11', '--steps', '1')
    base_workspace.write('cola.tsv', COLA * 2)
    before = base_workspace.read(kept, binary = True)

    result = run_cli(*(str(base_workspace.get('runs/r/model.safetensors')) if part == '{}' else part for part in command))
    assert result.fails(texts.OUTPUT_IS_DATA(kept)), result.stderr

    assert base_workspace.read(kept, binary = True) == before

def test_output_keeps_a_copy_of_the_training_data(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    start_run(run_cli, 'r', '11', '--steps', '1')

    # as in a moved or copied workspace, where the record names none of the files by path
    base_workspace.write('copy.bin', base_workspace.read('train.bin', binary = True))

    result = run_cli('generate', 'runs/r/model.safetensors', 'copy.bin', 'x', '11')
    assert result.fails(texts.OUTPUT_SAME_BYTES('copy.bin')), result.stderr
    assert base_workspace.read('copy.bin', binary = True) == b'abcd'

def test_generate_damaged_manifest_guards_an_existing_output(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture
):
    start_run(run_cli, 'r', '11', '--steps', '1')
    base_workspace.write('runs/r/manifest/model/manifest.json', '{')
    base_workspace.write('old.txt', 'old')
    generate = ('generate', 'runs/r/model.safetensors')

    result = run_cli(*generate, 'old.txt', 'x', '11', '--length', '1')
    assert result.notraceback() and 'manifest.json' in no_panel(result.stderr), result.stderr
    assert base_workspace.read('old.txt') == 'old'

    # nothing can be lost by writing a new file, so that does not need the manifest
    assert run_cli(*generate, 'new.txt', 'x', '11', '--length', '1').zero()

## messages ##

def test_train_and_bench_print_scores(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    def score(path: str) -> str: return f'Eval bpb: {json.loads(base_workspace.read(path).splitlines()[-1])['full']['bpb']:.4f}'

    start = start_run(run_cli, 'r', '11')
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

def test_messages_escape_control_characters(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    typed = '\x1b]0;title\x07'

    error = run_cli('train', 'start', 'model.json', '1', '--data', f'none{typed}')
    assert error.error('none\\x1b]0;title\\x07') and '\x1b' not in error.stderr, error.stderr

    start_run(run_cli, 'r', '11', '--steps', '1', '--sample', f'a{typed}', '1', '2')
    echoed = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1')

    assert echoed.zero() and 'a\\x1b]0;title\\x07' in echoed.stderr, echoed.stderr
    assert '\x1b' not in echoed.stderr
