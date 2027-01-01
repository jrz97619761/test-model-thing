from __future__ import annotations
import json

import pytest

import helpers.util as helpers
from helpers.cli import LONG

from tmt.runtime import sweep
from tmt.util.base import texts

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
    assert result.fails(texts.NO_ANSWER('Overwrite file', mock_workspace.resolve(mock_workspace.config))) and 'interrupted' not in result.stderr, result.stderr
    assert mock_workspace.read(mock_workspace.config) == 'existing'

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

    grid = f'{path}/{mock_workspace.grid}'
    mock_workspace.mkdir(path)
    mock_workspace.write(grid, 'existing')

    result = run_cli('init', path, input = 'n\n')
    assert result.check(helpers.CLIResult(), stdout = result.equal, stderr = result.ignore)

    assert mock_workspace.read(grid) == 'existing'
    assert f'Overwrite file {mock_workspace.resolve(grid)}?' in texts.unwrap(result.stderr)

    # stderr is not a terminal here, so a wrapped success line would break the path across lines
    assert str(mock_workspace.resolve(path)) in result.stderr
