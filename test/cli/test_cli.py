import json
import shlex
import subprocess
import sys
from importlib.resources import files
from types import SimpleNamespace

import pytest

@pytest.fixture
def manual():
    return files('tmt').joinpath('commands.md').read_text(encoding = 'utf-8')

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

@pytest.mark.parametrize('argv', [['--help'], ['-h'], ['help'], ['help', '--help']])
def test_help_forms_need_no_setup(run_cli, tmp_path, manual, monkeypatch, forbid_call, argv):
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    code, stdout, stderr = run_cli(*argv)
    assert code == 0
    if argv in (['--help'], ['-h']):
        assert stderr == f"tmt: running command '{argv[0]}'.\n"
        assert stdout.startswith('usage: tmt')
        assert 'tmt help' in stdout
        assert '## init' not in stdout
    elif argv == ['help']:
        assert stderr == ''
        assert stdout == manual
    else:
        assert stderr == ''
        section = manual.split('## help\n', 1)[1].split('\n## ', 1)[0]
        assert stdout == f'## help\n{section.rstrip()}\n'
    assert list(tmp_path.iterdir()) == []

def test_manual_topics(run_cli, tmp_path, manual, monkeypatch, forbid_call):
    from tmt.cli import cli, commands
    from tmt.runtime import checkpoint

    monkeypatch.setattr(checkpoint.model, 'Model', forbid_call)
    assert cli.manual() == manual
    for command in commands.COMMANDS:
        topic = command.name
        section = manual.split(f'## {topic}\n', 1)[1].split('\n## ', 1)[0]
        expected = f'## {topic}\n{section.rstrip()}\n'
        assert cli.manual(topic) == expected
        for argv in (['help', topic], ['--help', topic], ['-h', topic],
                     [topic, '--help'], [topic, '-h'], [topic, '--data', 'missing/*', '--help']):
            assert run_cli(*argv) == (0, expected, '')
            assert list(tmp_path.iterdir()) == []

@pytest.mark.parametrize(('argv', 'expected'), [
    ([], (False, None)), (['help'], (True, None)), (['help', 'train'], (True, 'train')),
    (['help', '--help'], (True, 'help')), (['-h'], (False, None)),
    (['--help', 'train'], (True, 'train')), (['--help', '--version'], (False, None)),
    (['train', '--help'], (True, 'train')), (['nonexistent', '-h'], (True, 'nonexistent')),
    (['--version', '--help'], (False, None)), (['--seed', '1', '--help'], (False, None)),
    (['train', '--data', 'x'], (False, None)),
])
def test_manual_topic(argv, expected):
    from tmt.cli.cli import get_manual

    assert get_manual(argv) == expected

@pytest.mark.parametrize('argv', [
    ['train'], ['sweep', 'grid.json', 'output'],
    ['generate', 'missing.safetensors', 'sample.bin', 'X'],
    ['benchmark', 'missing.safetensors', 'result.json'],
], ids=['train', 'sweep', 'generate', 'benchmark'])
def test_primary_seed_required_before_dispatch(run_cli, tmp_path, monkeypatch, forbid_call, argv):
    from tmt.cli import cli

    monkeypatch.setitem(cli.HANDLERS, argv[0], forbid_call)
    code, stdout, stderr = run_cli(*argv)
    assert (code, stdout) == (2, '')
    assert 'the following arguments are required: --seed' in stderr
    assert list(tmp_path.iterdir()) == []

@pytest.mark.parametrize(('argv', 'code', 'accepted'), [
    ('--seed 1 --help', 2, ('train', 'benchmark', 'generate', 'sweep')),
    ('--seed 1 train', 2, ('train', 'benchmark', 'generate', 'sweep')),
    ('--data=train.bin train', 2, ('train', 'evaluate', 'sweep')),
    ('--resume train model', 2, ('train',)),
    ('--windows 2 evaluate model', 2, ('evaluate',)),
    ('--vers', 0, None),
    ('--bogus train', 2, None),
    ('-- train', 2, None),
    ('unknown', 2, None),
], ids = ['seed-help', 'seed-train', 'data', 'resume', 'windows',
          'version-abbrev', 'unknown-option', 'delimiter', 'unknown-command'])
def test_leading_options(run_cli, tmp_path, argv, code, accepted):
    args = shlex.split(argv)
    actual_code, stdout, stderr = run_cli(*args)
    assert actual_code == code
    if accepted is None:
        assert 'must come after the command name' not in stderr
    else:
        assert stdout == ''
        name = args[0].split('=')[0]
        assert f"{name} must come after the command name, commands that accept it are: {', '.join(accepted)}" in stderr
    assert list(tmp_path.iterdir()) == []

@pytest.mark.parametrize(('argv', 'message'), [
    (['help', 'nonexistent'], 'unknown help topic'),
    (['--help', 'nonexistent'], 'unknown help topic'),
    (['-h', 'nonexistent'], 'unknown help topic'),
    (['nonexistent', '--help'], 'unknown help topic'),
    (['help', 'train', 'sweep'], 'help accepts at most one topic'),
])
def test_help_errors(run_cli, tmp_path, argv, message):
    code, stdout, stderr = run_cli(*argv)
    assert (code, stdout) == (2, '')
    assert message in stderr
    assert list(tmp_path.iterdir()) == []

def test_interrupt_wrapper(monkeypatch, capsys):
    from tmt.cli import cli, commands

    delegated = []
    monkeypatch.setattr(sys, 'excepthook', lambda kind, *rest: delegated.append(kind))

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        commands.wrap_interrupt(interrupt)()
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    sys.excepthook(ValueError, ValueError('other'), None)
    assert capsys.readouterr().err == 'tmt: interrupted\n'
    assert delegated == [ValueError]

    monkeypatch.setattr(sys, 'excepthook', lambda kind, *rest: delegated.append(kind))
    monkeypatch.setattr(cli, 'setup', interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.main(['train'])
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    assert capsys.readouterr().err == 'tmt: interrupted\n'
