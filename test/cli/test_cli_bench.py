from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import helpers.util as helpers
from helpers.cli import COLA

from tmt.runtime import runtime
from tmt.util.base import texts

## eval ##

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
    assert result.fails(texts.VAL_NUMBER_POSITIVE("Byte documents (eval glob 'short.bin', byte budget 8192)", 0, True))

    assert not base_workspace.exists('missing.json')

@pytest.mark.parametrize(('extra', 'message'), [
    (('--length', '0'), texts.VAL_NUMBER_POSITIVE('--length', 0, True)),
    (('--window', '1', '--window', '0'), texts.VAL_NUMBER_POSITIVE('--window', 0, True)),
    (('--length', '1'), texts.VAL_NUMBER_POSITIVE("Byte documents (eval glob 'eval.bin', byte budget 1)", 0, True)),
], ids = ['length', 'window', 'budget'])
def test_eval_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    extra: helpers.CLIArgs, message: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('bench', 'eval', str(checkpoint), base_workspace.score, '--data', 'eval.bin', *extra)
    assert result.fails(message), result.stderr

    assert not base_workspace.exists(base_workspace.score)

## bench ##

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

@pytest.mark.parametrize(('extra', 'message'), [
    (('--epochs', '0'), texts.VAL_NUMBER_POSITIVE('--epochs', 0, True)),
    (('--split', '-0.1'), texts.VAL_NUMBER_BOUNDED('--split', -0.1, '>= 0')),
    (('--split', '1.5'), texts.VAL_NUMBER_BOUNDED('--split', 1.5, '<= 1')),
    (('--split', 'nan'), texts.VAL_NUMBER_FINITE('--split', float('nan'))),
    (('--data', 'missing.tsv'), texts.VAL_PATH_EXISTS('missing.tsv')),
], ids = ['epochs', 'split-low', 'split-high', 'split-nan', 'missing-cola'])
def test_bench_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    extra: helpers.CLIArgs, message: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    cola = base_workspace.set_cwd('data/cola')
    cola.mkdir('')
    cola.write('dev.tsv', COLA)

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('bench', 'bench', str(checkpoint), base_workspace.score, '11', *extra)
    assert result.fails(message), result.stderr

    assert not base_workspace.exists(base_workspace.score)

## generate ##

@pytest.mark.parametrize(('prompt', 'extra', 'message'), [
    ('', (), texts.VAL_ITER_NONEMPTY('PROMPT', False)),
    ('\udcff', (), texts.VAL_TRYCATCH(UnicodeEncodeError('utf-8', '', 0, 0, ''), texts.FILES_INVALID_UTF8('PROMPT'))),
    ('prompt', ('--length=-1', ), texts.VAL_NUMBER_POSITIVE('--length', -1, False)),
    ('prompt', ('--temp=nan', ), texts.VAL_NUMBER_FINITE('--temp', float('nan'))),
    ('prompt', ('--temp=inf', ), texts.VAL_NUMBER_FINITE('--temp', float('inf'))),
    ('prompt', ('--temp=-inf', ), texts.VAL_NUMBER_FINITE('--temp', float('-inf'))),
], ids = ['empty', 'utf8', 'length', 'nan', 'inf', '-inf'])
def test_generate_invalid_options(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    prompt: str, extra: helpers.CLIArgs, message: str
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt, 'load', forbid_call)

    result = run_cli('generate', str(checkpoint), 'out.bin', prompt, '11', *extra)
    assert result.fails(message), result.stderr

    assert not base_workspace.exists('out.bin')

@pytest.mark.parametrize(('extra', 'length', 'temp'), [
    ((), 512, -1.0), (('--length', '3', '--temp', '0.75'), 3, 0.75),
], ids = ['defaults', 'options'])
def test_generate_dispatch(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, record_call_helper: helpers.RecordCallHelper,
    extra: helpers.CLIArgs, length: int, temp: float
):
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
