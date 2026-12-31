from __future__ import annotations
import io
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

import helpers.util as helpers

from tmt.util.progress import Count, Progress

## versions ##

@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> helpers.VersionFixture:
    from importlib import metadata as package_metadata

    def install(direct_url: str | None) -> None:
        dist = SimpleNamespace(version = '0.1.0', read_text = lambda _: direct_url)
        monkeypatch.setattr(package_metadata, 'distribution', lambda _: dist)

    return install

@pytest.mark.parametrize(('direct_url', 'commit'), [
    (None, 'unknown'), ('{"vcs_info":{"commit_id":"abc123"}}', 'abc123'),
    ('{"dir_info":{},"url":"file:///nowhere"}', 'unknown'),
], ids = ['missing', 'vcs', 'folder'])
def test_version(
    monkeypatch: pytest.MonkeyPatch, run_cli: helpers.CLIFixture,
    mock_workspace: helpers.MockWorkspace,
    installed: helpers.VersionFixture, forbid_call: helpers.ForbidCall,
    direct_url: str | None, commit: str
):
    installed(direct_url)
    monkeypatch.setattr(subprocess, 'run', forbid_call)

    assert run_cli('--version').check(
        helpers.CLIResult(0, stdout = f'tmt 0.1.0, commit {commit}\n'),
        stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.equal
    )

    assert list(mock_workspace.iterdir()) == []

@pytest.mark.parametrize(('folder', 'found'), [
    ('repo', True), ('repo/inside', False), ('plain', False),
], ids = ['checkout', 'inside', 'plain'])
def test_version_editable(
    run_cli: helpers.CLIFixture,
    mock_workspace_factory: helpers.MockWorkspaceFactory,
    installed: helpers.VersionFixture,
    folder: str, found: bool
):
    root: helpers.MockWorkspace = mock_workspace_factory('editable')
    root.mkdir('repo/inside')
    root.write('repo/inside/file', 'x')
    root.mkdir('plain')

    git = ['git', '-C', str(root.get('repo')), '-c', 'user.name=test', '-c', 'user.email=none', '-c', 'commit.gpgsign=false']
    
    for args in (['init', '-q'], ['add', '.'], ['commit', '-q', '-m', 'x']):
        subprocess.run([*git, *args], check = True)

    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output = True, text = True, check = True).stdout.strip()

    installed(json.dumps({'dir_info': {'editable': True}, 'url': root.as_uri(folder)}))

    assert run_cli('--version').check(
        helpers.CLIResult(0, f'tmt 0.1.0, commit {head if found else 'unknown'}\n', ''),
        stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.equal
    )

def test_version_editable_no_git(
    monkeypatch: pytest.MonkeyPatch, run_cli: helpers.CLIFixture,
    mock_workspace: helpers.MockWorkspace, installed: helpers.VersionFixture
):
    def missing(*args, **kwargs): raise FileNotFoundError('git')

    installed(json.dumps({'dir_info': {'editable': True}, 'url': mock_workspace.as_uri()}))
    monkeypatch.setattr(subprocess, 'run', missing)

    assert run_cli('--version').check(
        helpers.CLIResult(0, 'tmt 0.1.0, commit unknown\n', ''),
        stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.equal
    )

COMMANDS = [
    (), ('init', ), ('tokenizer', ), ('tokenizer', 'convert'), ('train', ), ('train', 'start'), ('train', 'resume'),
    ('train', 'inspect'), ('train', 'list'), ('bench', ), ('bench', 'eval'), ('bench', 'bench'), ('generate', ),
    ('sweep', ), ('runs', ), ('config', ), ('config', 'grid'), ('check', ),
]

## help ##

@pytest.mark.parametrize('flag', ['--help', '-h'])
@pytest.mark.parametrize('command', COMMANDS, ids = lambda command: ' '.join(command) or 'tmt')
def test_help_no_setup(
    run_cli: helpers.CLIFixture, mock_workspace: helpers.MockWorkspace,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    command: helpers.CLIArgs, flag: str
):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)

    result = run_cli(*command, flag)
    assert result.check(helpers.CLIResult(0, 'Usage', ''), stdout = helpers.CLIResult.include, stderr = helpers.CLIResult.ignore)

    assert list(mock_workspace.iterdir()) == []

TRAIN_HELP = '--data GLOB Training document glob [default: data/train/**]'
EVAL_HELP = '--eval-data GLOB Held-out evaluation document glob [default: data/eval/**]'
DEV_HELP = '--dev-data GLOB Sweep development document glob [default: data/dev/**]'
RESUME_HELP = (
    '--data GLOB Training document glob [default: (last run\'s, else \'data/train/**\')]',
    '--eval-data GLOB Held-out evaluation document glob [default: (last run\'s, else \'data/eval/**\')]',
    '--length INTEGER Held-out evaluation input budget, in bytes [default: (last run\'s, else 8192)]',
    'Optimizer steps to train beyond the checkpoint'
)

@pytest.mark.parametrize(('command', 'expected', 'absent'), [
    (('bench', 'bench'), ('--data PATH CoLA TSV file path [default: data/cola/dev.tsv]', ), ('--eval-data', '--dev-data')),
    (('bench', 'eval'), ('--data GLOB Held-out evaluation document glob [default: data/eval/**]', ), ('--eval-data', '--dev-data')),
    (('train', 'start'), (TRAIN_HELP, EVAL_HELP), ('--dev-data', )),
    (('train', 'resume'), RESUME_HELP, ('--dev-data', )),
    (('sweep', ), (TRAIN_HELP, EVAL_HELP, DEV_HELP), ()),
], ids = ['bench', 'eval', 'start', 'resume', 'sweep'])
def test_help_glob_path_naming(
    run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture,
    command: helpers.CLIArgs, expected: helpers.CLIArgs, absent: helpers.CLIArgs
):
    result = run_cli(*command, '--help')
    assert result.zero(), result.stderr

    # the help table wraps each column
    text = no_panel(result.stdout)

    assert all(line in text for line in expected)
    assert not any(flag in text for flag in absent)

@pytest.mark.parametrize(('command', 'expected', 'absent'), [
    (('train', 'start'), ('--no-keep-best', ), ()),
    (('train', 'resume'), ('--no-keep-best', '(last run\'s, else off)'), ()),
    (('runs', ), ('bits per byte', 'upd/s is training steps per second', '± is the standard deviation'), ()),
    (('tokenizer', ), ('Convert tokenizer files.', ), ('Import', )),
], ids = ['start', 'resume', 'runs', 'tokenizer'])
def test_help_wording(
    run_cli: helpers.CLIFixture, no_panel: helpers.StringFixture,
    command: helpers.CLIArgs, expected: helpers.CLIArgs, absent: helpers.CLIArgs
):
    result = run_cli(*command, '--help')
    assert result.zero(), result.stderr

    text = no_panel(result.stdout)

    assert all(part in text for part in expected), result.stdout
    assert not any(part in text for part in absent)

## invalid args ##

@pytest.mark.parametrize('argv', [
    ['train', 'start', 'model.json'], ['train', 'resume', 'model.safetensors'],
    ['sweep', 'grid.json', 'model.json', 'output'],
    ['generate', 'model.safetensors', 'sample.bin', 'X'],
    ['bench', 'bench', 'model.safetensors', 'result.json'],
], ids = ['start', 'resume', 'sweep', 'generate', 'bench'])
def test_dispatch_seed_required(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    forbid_call: helpers.ForbidCall,
    argv: list[str]
):
    from tmt.runtime import checkpoint as checkpoint_tmt

    monkeypatch.setattr(checkpoint_tmt.model, 'Model', forbid_call)
    before = set(base_workspace.iterdir())

    result = run_cli(*argv)
    assert result.check(helpers.CLIResult(2, stderr = 'Missing parameter: seed'), stdout = helpers.CLIResult.equal)

    assert set(base_workspace.iterdir()) == before

@pytest.mark.parametrize('argv', [
    ['unknown'], ['train', 'unknown'], ['--bogus', 'init'], ['init', '--bogus'], ['--', 'init', 'x', 'y'],
], ids = ['command', 'subcommand', 'leading-option', 'option', 'extra-argument'])
def test_invalid_args(
    run_cli: helpers.CLIFixture, mock_workspace: helpers.MockWorkspace,
    argv: list[str]
):
    result = run_cli(*argv)
    assert result.check(helpers.CLIResult(2), stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.ignore)

    assert list(mock_workspace.iterdir()) == []

## err handling ##

def test_exit_codes(
    run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    import rich_click as click
    from tmt.cli import setup

    @click.command()
    @click.pass_context
    def stop(ctx): ctx.exit(3)

    monkeypatch.setitem(setup.tmt.commands, 'stop', stop)
    assert run_cli('stop').check(helpers.CLIResult(3), stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.equal)

def test_usage_error_prints_brackets(run_cli: helpers.CLIFixture):
    result = run_cli('train', 'inspect', '[red]dir/x.safetensors')
    assert result.error("'[red]dir/x.safetensors' does not exist", 2), result.stderr

def test_broken_pipe_exits_quietly(
    run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    import errno
    import rich_click as click
    from tmt.cli import setup

    @click.command()
    def pipe(): raise BrokenPipeError(errno.EPIPE, 'Broken pipe')

    monkeypatch.setitem(setup.tmt.commands, 'pipe', pipe)
    
    # click exits 1 without an error box once the reader of stdout is gone
    assert run_cli('pipe').check(helpers.CLIResult(1), stdout = helpers.CLIResult.equal, stderr = helpers.CLIResult.equal)

## status display ##

TRAINING = Progress('evaluating', Count('step', 5, 10), Count('target', 2, 3), opt_step = 25, loss = 1.5)

@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> io.StringIO:
    from rich.console import Console
    from tmt.cli import setup

    monkeypatch.setenv('TERM', 'xterm')  # a dumb terminal has no cursor to hide
    screen = io.StringIO()
    screen.isatty = lambda: True

    console = Console(file = screen, force_terminal = True, force_interactive = True, width = 100)
    monkeypatch.setattr(setup, 'console', lambda: console)
    return screen

@pytest.mark.parametrize(('width', 'bar'), [(100, True), (50, False), (20, False)])
def test_status_width(width: int, bar: bool):
    from rich.console import Console
    from tmt.cli import setup

    status = setup.Status('Training model')
    status.report(TRAINING)

    screen = io.StringIO()
    Console(file = screen, width = width).print(status)
    lines = screen.getvalue().splitlines()

    assert all(len(line) <= width for line in lines)
    assert sum('━' in line for line in lines) == bar

    text = ' '.join(' '.join(lines).split())
    assert 'step 5 / 10, elapsed ' in text
    assert 'opt step 25, loss 1.5000, ' in text
    assert text.endswith('evaluating target 2 / 3')

@pytest.mark.parametrize(('seconds', 'text'), [(0.5, '0.50s'), (59.99, '59.99s'), (992.4, '0:16:32')])
def test_duration(seconds: float, text: str):
    from tmt.cli import setup

    assert setup.duration(seconds) == text

def test_status_estimates(monkeypatch: pytest.MonkeyPatch):
    from tmt.cli import setup

    now = [0.0]
    monkeypatch.setattr(setup, 'time', SimpleNamespace(perf_counter = lambda: now[0]))
    status = setup.Status('Training model')

    def report(at: float, done: int, phase: str | None = None, **fields) -> str:
        now[0] = at
        status.report(Progress(phase, Count('step', done, 100), opt_step = done, **fields))
        return ', '.join(status.details(status.event))

    report(0, 0)
    assert report(10, 10) == 'opt step 10, 1.0 updates/s, 0:01:30 left'

    # an eval takes time, which the rate leaves out and the time left counts
    report(10, 10, 'evaluating')
    report(110, 10, 'evaluating')
    report(110, 10)
    assert report(120, 20) == 'opt step 20, 1.0 updates/s, 0:08:00 left'
    assert report(120, 20, time_left = 30.0) == 'opt step 20, 1.0 updates/s, 30.00s left'

    # the next candidate starts its own rate
    report(200, 0)
    assert report(250, 50, run = Count('candidate', 2, 2)) == 'opt step 50, 1.0 updates/s, 50.00s left in this candidate'

    with setup.pause_status(status): now[0] += 1000
    assert status.elapsed == 250

def test_status_pauses_and_restores_cursor(terminal: io.StringIO):
    from tmt.cli import setup

    hide, show = '\x1b[?25l', '\x1b[?25h'

    with pytest.raises(OSError):
        with setup.Status('Training model') as status:
            status.report(TRAINING)

            with setup.pause_status(status):
                before = terminal.getvalue()
                assert before.count(hide) == before.count(show) == 1

                status.report(Progress('saving'))
                assert terminal.getvalue() == before

            raise OSError

    assert terminal.getvalue().count(hide) == terminal.getvalue().count(show) == 2

def test_status_survives_a_closed_terminal(terminal: io.StringIO):
    from tmt.cli import setup

    def closed(*_) -> None: raise OSError(5, 'Input/output error')

    with setup.Status('Training model') as status:
        status.report(TRAINING)
        terminal.write = closed

        status.report(Progress('saving'))
        status.report(Progress(warning = 'late'))

def test_status_messages_escape_control_characters(capsys: pytest.CaptureFixture):
    from tmt.cli import setup

    setup.warning('[b]warned\x1b[31m')
    with pytest.raises(KeyboardInterrupt), setup.on_interrupt(lambda: 'saved\x1b]0;title\x07'): raise KeyboardInterrupt

    err = capsys.readouterr().err
    assert '[b]warned\\x1b[31m' in err and 'saved\\x1b]0;title\\x07' in err
    assert '\x1b' not in err

def test_prompt_without_stdin(monkeypatch: pytest.MonkeyPatch, mock_workspace: helpers.MockWorkspace):
    from tmt.cli import setup
    from tmt.util.base.errors import TMTError

    mock_workspace.write('kept', 'x')
    monkeypatch.setattr(sys, 'stdin', None)  # as after <&- in a shell

    with pytest.raises(TMTError, match = 'No input to answer'):
        setup.can_write(mock_workspace.get('kept'), setup.Status('Writing'))

@pytest.mark.parametrize(('data', 'added'), [
    (b'text', '\n'), (b'text\n', ''),
], ids = ['unfinished', 'finished'])
def test_piped_output_leaves_the_status_its_own_line(
    monkeypatch: pytest.MonkeyPatch, terminal: io.StringIO, data: bytes, added: str
):
    from tmt.cli import setup

    monkeypatch.setattr(setup, 'stdout_is_terminal', lambda: False)
    monkeypatch.setattr(setup, 'binary_stdout', io.BytesIO)

    setup.write_stdout(data)
    assert terminal.getvalue() == added

@pytest.mark.parametrize('color', [False, True], ids = ['plain', 'force-color'])
def test_status_redirected_prints_nothing(monkeypatch: pytest.MonkeyPatch, terminal: io.StringIO, color: bool):
    from tmt.cli import setup

    terminal.isatty = lambda: False
    if not color: setup.console().is_interactive = False

    with setup.Status('Training model') as status:
        status.report(TRAINING)
        status.report(Progress('saving'))

    assert terminal.getvalue() == ''
