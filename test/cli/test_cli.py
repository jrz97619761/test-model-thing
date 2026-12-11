import json
import subprocess
from types import SimpleNamespace

import pytest

@pytest.fixture
def installed(monkeypatch):
    from importlib import metadata as package_metadata

    def install(direct_url):
        dist = SimpleNamespace(version = '0.1.0', read_text = lambda name: direct_url)
        monkeypatch.setattr(package_metadata, 'distribution', lambda name: dist)

    return install

@pytest.mark.parametrize(('direct_url', 'commit'), [
    (None, 'unknown'), ('{"vcs_info":{"commit_id":"abc123"}}', 'abc123'),
    ('{"dir_info":{},"url":"file:///nowhere"}', 'unknown'),
], ids = ['missing', 'vcs', 'folder'])
def test_version(monkeypatch, run_cli, tmp_path, installed, forbid_call, direct_url, commit):
    installed(direct_url)
    monkeypatch.setattr(subprocess, 'run', forbid_call)
    assert run_cli('--version') == (0, f'tmt 0.1.0, commit {commit}\n', '')
    assert list(tmp_path.iterdir()) == []

@pytest.mark.parametrize(('folder', 'found'), [
    ('repo', True), ('repo/inside', False), ('plain', False),
], ids = ['checkout', 'inside', 'plain'])
def test_version_editable(run_cli, tmp_path_factory, installed, folder, found):
    root = tmp_path_factory.mktemp('editable')
    (root / 'repo' / 'inside').mkdir(parents = True)
    (root / 'repo' / 'inside' / 'file').write_text('x')
    (root / 'plain').mkdir()

    git = ['git', '-C', str(root / 'repo'), '-c', 'user.name=test', '-c', 'user.email=none', '-c', 'commit.gpgsign=false']
    for args in (['init', '-q'], ['add', '.'], ['commit', '-q', '-m', 'x']):
        subprocess.run([*git, *args], check = True)
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output = True, text = True, check = True).stdout.strip()

    installed(json.dumps({'dir_info': {'editable': True}, 'url': (root / folder).as_uri()}))
    assert run_cli('--version') == (0, f'tmt 0.1.0, commit {head if found else "unknown"}\n', '')

def test_version_editable_without_git(monkeypatch, run_cli, tmp_path, installed):
    def missing(*args, **kwargs): raise FileNotFoundError('git')

    installed(json.dumps({'dir_info': {'editable': True}, 'url': tmp_path.as_uri()}))
    monkeypatch.setattr(subprocess, 'run', missing)
    assert run_cli('--version') == (0, 'tmt 0.1.0, commit unknown\n', '')

COMMANDS = [
    (), ('init', ), ('tokenizer', ), ('tokenizer', 'convert'), ('train', ), ('train', 'start'), ('train', 'resume'),
    ('train', 'inspect'), ('train', 'list'), ('bench', ), ('bench', 'eval'), ('bench', 'bench'), ('generate', ),
    ('sweep', ),
]

@pytest.mark.parametrize('flag', ['--help', '-h'])
@pytest.mark.parametrize('command', COMMANDS, ids = lambda command: ' '.join(command) or 'tmt')
def test_help_needs_no_setup(run_cli, tmp_path, monkeypatch, forbid_call, command, flag):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    code, stdout, stderr = run_cli(*command, flag)
    assert code == 0, stderr
    assert 'Usage' in stdout
    assert list(tmp_path.iterdir()) == []

TRAIN_HELP = '--data GLOB Training document glob [default: data/train/**]'
EVAL_HELP = '--eval-data GLOB Held-out evaluation document glob [default: data/eval/**]'
DEV_HELP = '--dev-data GLOB Sweep development document glob [default: data/dev/**]'

@pytest.mark.parametrize(('command', 'expected', 'absent'), [
    (('bench', 'bench'), ('--data PATH CoLA TSV file path [default: data/cola/dev.tsv]', ), ('--eval-data', '--dev-data')),
    (('bench', 'eval'), ('--data GLOB Held-out evaluation document glob [default: data/eval/**]', ), ('--eval-data', '--dev-data')),
    (('train', 'start'), (TRAIN_HELP, EVAL_HELP), ('--dev-data', )),
    (('train', 'resume'), (TRAIN_HELP, EVAL_HELP), ('--dev-data', )),
    (('sweep', ), (TRAIN_HELP, EVAL_HELP, DEV_HELP), ()),
], ids = ['bench', 'eval', 'start', 'resume', 'sweep'])
def test_data_help_names_each_input(run_cli, command, expected, absent):
    code, stdout, stderr = run_cli(*command, '--help')
    assert code == 0, stderr
    # the help table wraps each column, so compare the text with borders and line breaks removed
    text = ' '.join(stdout.replace('│', '').split())
    assert all(line in text for line in expected)
    assert not any(flag in text for flag in absent)

@pytest.mark.parametrize('argv', [
    ['train', 'start', 'model.json'], ['train', 'resume', 'model.safetensors'],
    ['sweep', 'grid.json', 'model.json', 'output'],
    ['generate', 'model.safetensors', 'sample.bin', 'X'],
    ['bench', 'bench', 'model.safetensors', 'result.json'],
], ids = ['start', 'resume', 'sweep', 'generate', 'bench'])
def test_seed_required_before_dispatch(workspace, saved_model, run_cli, monkeypatch, forbid_call, argv):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    before = set(workspace.iterdir())
    code, stdout, stderr = run_cli(*argv)
    assert (code, stdout) == (2, '')
    assert 'SEED' in stderr
    assert set(workspace.iterdir()) == before

@pytest.mark.parametrize('argv', [
    ['unknown'], ['train', 'unknown'], ['--bogus', 'init'], ['init', '--bogus'], ['--', 'init', 'x', 'y'],
], ids = ['command', 'subcommand', 'leading-option', 'option', 'extra-argument'])
def test_usage_errors(run_cli, tmp_path, argv):
    code, stdout, _ = run_cli(*argv)
    assert (code, stdout) == (2, '')
    assert list(tmp_path.iterdir()) == []

def test_command_exit_code(run_cli, monkeypatch):
    import rich_click as click
    from tmt.cli import setup

    @click.command()
    @click.pass_context
    def stop(ctx): ctx.exit(3)

    monkeypatch.setitem(setup.tmt.commands, 'stop', stop)
    assert run_cli('stop') == (3, '', '')

def test_broken_pipe_exits_quietly(run_cli, monkeypatch):
    import errno
    import rich_click as click
    from tmt.cli import setup

    @click.command()
    def pipe(): raise BrokenPipeError(errno.EPIPE, 'Broken pipe')

    monkeypatch.setitem(setup.tmt.commands, 'pipe', pipe)
    # click exits 1 without an error box once the reader of stdout is gone
    assert run_cli('pipe') == (1, '', '')

def test_init_prompt_on_stderr(run_cli, tmp_path):
    # Brackets in the path would be read as Rich markup and dropped from the prompt.
    grid = tmp_path / 'ws[draft]' / 'grid.json'
    grid.parent.mkdir()
    grid.write_text('existing')
    code, stdout, stderr = run_cli('init', grid.parent.name, input = 'n\n')
    assert (code, stdout) == (0, '')
    assert grid.read_text() == 'existing'
    # Rich wraps long prompts to the console width.
    assert ''.join(f'Overwrite file {grid}?'.split()) in ''.join(stderr.split())
