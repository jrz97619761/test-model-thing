import shlex
import sys
from importlib.resources import files
from types import SimpleNamespace

import pytest


@pytest.fixture
def manual():
    return files('tmt').joinpath('commands.md').read_text(encoding = 'utf-8')


@pytest.mark.parametrize(('metadata', 'commit'), [
    (None, 'unknown'), ('{"vcs_info":{"commit_id":"abc123"}}', 'abc123'),
], ids=['missing', 'vcs'])
def test_version(monkeypatch, run_cli, tmp_path, metadata, commit):
    from importlib import metadata as package_metadata

    dist = SimpleNamespace(version = '0.1.0', read_text = lambda name: metadata)
    monkeypatch.setattr(package_metadata, 'distribution', lambda name: dist)
    assert run_cli('--version') == (0, f'tmt 0.1.0, commit {commit}\n', '')
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('argv', [
    ['--help'], ['-h'], ['help'], ['help', 'train'], ['help', '--help'],
    ['--help', 'train'], ['-h', 'train'], ['train', '--help'], ['train', '-h'],
    ['train', '--data', 'missing/*', '--help'],
])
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
        topic = 'help' if argv[:2] == ['help', '--help'] else 'train'
        section = manual.split(f'## {topic}\n', 1)[1].split('\n## ', 1)[0]
        assert stdout == f'## {topic}\n{section.rstrip()}\n'
    assert list(tmp_path.iterdir()) == []


def test_manual_topics(run_cli, manual):
    from tmt.cli import cli, commands

    assert cli.manual() == manual
    assert run_cli('help') == (0, manual, '')
    for command in commands.COMMANDS:
        topic = command.name
        section = manual.split(f'## {topic}\n', 1)[1].split('\n## ', 1)[0]
        expected = f'## {topic}\n{section.rstrip()}\n'
        assert cli.manual(topic) == expected
        for argv in (['help', topic], ['--help', topic], ['-h', topic],
                     [topic, '--help'], [topic, '-h'], [topic, '--data', 'missing/*', '--help']):
            assert run_cli(*argv) == (0, expected, '')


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


@pytest.mark.parametrize(('argv', 'accepted'), [
    ('--seed 1 --help', ('train', 'benchmark', 'generate', 'sweep')),
    ('--seed 1 train', ('train', 'benchmark', 'generate', 'sweep')),
    ('--data=train.bin train', ('train', 'evaluate', 'sweep')),
    ('--resume train model', ('train',)),
    ('--windows 2 evaluate model', ('evaluate',)),
])
def test_command_option_before_command(run_cli, tmp_path, argv, accepted):
    args = shlex.split(argv)
    code, stdout, stderr = run_cli(*args)
    assert (code, stdout) == (2, '')
    name = args[0].split('=')[0]
    assert f"{name} must come after the command name, commands that accept it are: {', '.join(accepted)}" in stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(('argv', 'code'), [
    (['--vers'], 0), (['--bogus', 'train'], 2), (['--', 'train'], 2),
    (['unknown'], 2),
])
def test_other_leading_options_use_parser(run_cli, tmp_path, argv, code):
    result = run_cli(*argv)
    assert result[0] == code
    assert 'must come after the command name' not in result[2]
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
