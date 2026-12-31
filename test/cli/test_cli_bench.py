from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import helpers.util as helpers
from helpers.cli import COLA

from tmt.runtime import runtime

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
