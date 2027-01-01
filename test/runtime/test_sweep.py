from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from collections.abc import Callable

import pytest

import helpers.util as helpers
from helpers.blocks import NarrowOutput

from tmt.model.blocks import BLOCKS, TMT0Block
from tmt.runtime import checkpoint, sweep
from tmt.util.base import texts, types
from tmt.util.base.types import Entry
from tmt.util.base.errors import TMTError
from tmt.util import configs, progress

def setup_sweep(workspace: helpers.MockWorkspace, mock: helpers.MockConfig) -> tuple[list[Path], Path, Path]:
    workspace.write(workspace.config, json.dumps(checkpoint.validate_config(mock.config).dump()))
    workspace.write(workspace.grid, json.dumps(mock.grid))

    names = [f'{name}.bin' for name in ('train', 'eval', 'dev')]
    for name in names: workspace.write(name, b'abcd')

    return [workspace.get(name) for name in names], workspace.get(workspace.grid), workspace.get(workspace.config)

def sweep_settings(
    paths: list[types.FilePath], grid: types.FilePath, config: types.FilePath, output: Path, **changes: Any
) -> sweep.SweepSettings:
    return sweep.SweepSettings(
        *(str(path) for path in paths), grid, config, output,
        'run', 11, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), 4
    )._replace(**changes)

def run_sweep(
    paths: list[types.FilePath], grid: types.FilePath, config: types.FilePath, output: Path,
    callback: progress.Callback = progress.ignore, keep_going: bool = False, resume: bool = False, **changes: Any
) -> dict[str, Any] | None:
    settings = sweep_settings(paths, grid, config, output, **changes)
    return sweep.sweep(settings, callback, keep_going, resume).best

def read_rows(output: Path, name: str = 'results.jsonl') -> list[dict[str, Any]]:
    return [json.loads(line) for line in (output / name).read_text().splitlines()]

@pytest.mark.parametrize(('grid', 'message'), [
    ([], texts.VAL_INSTANCE('sweep grid', list, dict)),
    ({'seed': []}, texts.VAL_ITER_NONEMPTY("sweep grid axis 'seed'", False)),
    ({'seed': [-1]}, texts.VAL_NUMBER_SEED('Sweep grid seed', -1)),
    ({'seed': [2 ** 64]}, texts.VAL_NUMBER_SEED('Sweep grid seed', 2 ** 64)),
    ({'seed': [True]}, texts.VAL_INSTANCE('Sweep grid seed', bool, int | float)),
    ({'tokenizer': [None]}, texts.CONFIG_SETTING_UNKNOWN('sweep grid key', 'tokenizer')),
    ({'core': {'dim': [0]}}, texts.VAL_NUMBER_POSITIVE('config.core.dim', 0, True)),
    ({'modules': {'block': [['missing']]}}, texts.VAL_DICT_KEY('config.modules.block', 'missing', BLOCKS)),
    ({'modules': {'block': ['tmt0']}}, texts.CONFIG_GRID_LISTS('modules.block', ['tmt0'])),
    ({'modules': {'block': [['tmt0', 'tmt0']]}}, texts.CONFIG_LAYERS(1, 2)),
    ({'core': {'dim': 4}}, texts.VAL_INSTANCE("sweep grid axis 'core.dim'", int, list)),
    ({'core': [4]}, texts.VAL_INSTANCE("sweep grid section 'core'", list, dict)),
    ({'core': {'layer': [1]}}, texts.CONFIG_SETTING_UNKNOWN('sweep grid key', 'core.layer')),
    ({'dim': [4]}, texts.CONFIG_SETTING_UNKNOWN('sweep grid key', 'dim')),
    ({'custom': [{'type': 'tmt0', 'data': {'spred': [1]}}]}, texts.CONFIG_SETTING_UNKNOWN('sweep grid key', 'custom.tmt0.spred')),
    ({'custom': [{'type': 'other', 'data': {}}]}, texts.CONFIG_GRID_CUSTOM('sweep grid custom[0]', 'other')),
], ids = [
    'list', 'empty-axis', 'seed-low', 'seed-high', 'seed-bool', 'tokenizer', 'dim-zero', 'unknown-block',
    'block-string', 'block-layers',
    'axis-scalar', 'section-list', 'misspelled', 'flat-key', 'custom-misspelled', 'custom-type'
])
def test_sweep_invalid_grid_precedes_data_and_output(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    grid: Any, message: str
):
    paths, grid_path, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))
    monkeypatch.setattr(sweep.checkpoint, 'ByteFiles', forbid_call)
    with helpers.fails(message):
        run_sweep(paths, grid_path, config, mock_workspace.get('out'))
    assert not mock_workspace.exists('out')

@pytest.mark.parametrize('name', ['', '.', '..', '../esc', 'a/b', 'a\\b'],
                         ids = ['empty', 'dot', 'dot-dot', 'parent', 'slash', 'backslash'])
def test_sweep_invalid_name_precedes_file_access(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    name: str
):
    monkeypatch.setattr(sweep.checkpoint, 'load_config', forbid_call)
    with helpers.fails(texts.VAL_STR_FILENAME(name)):
        run_sweep(['missing'] * 3, 'missing', 'missing', mock_workspace.get('sweeps/out'), name = name)
    assert not any(mock_workspace.iterdir())

@pytest.mark.parametrize('seed', [-1, 2 ** 64])
def test_sweep_invalid_seed_precedes_file_access(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: int
):
    monkeypatch.setattr(sweep.checkpoint, 'load_config', forbid_call)
    with pytest.raises(TMTError):
        run_sweep(['missing'] * 3, 'missing', 'missing', mock_workspace.get('out'), seed = seed)
    assert not mock_workspace.exists('out')

@pytest.mark.parametrize('index', [1, 2])
def test_sweep_missing_held_out_data_precedes_output(mock_workspace: helpers.MockWorkspace, index: int):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    paths[index] = mock_workspace.get('missing')
    with pytest.raises(TMTError):
        run_sweep(paths, grid, config, mock_workspace.get('out'))
    assert not mock_workspace.exists('out')

def test_sweep_runs_grid_and_records_results(mock_workspace: helpers.MockWorkspace):
    mock = helpers.MockConfig()
    paths, grid, config = setup_sweep(mock_workspace, mock)
    output = mock_workspace.get('out')
    best = run_sweep(paths, grid, config, output)
    rows = read_rows(output)
    assert [row['training']['seed'] for row in rows] == [11, 22]
    assert best == min(rows, key = lambda row: row['eval']['full']['bpb'])
    record = json.loads((output / 'sweep.json').read_text())
    assert record['grid'] == {'seed': [11, 22]}
    assert record['model'] == mock.config.dump()
    assert record['training'] == {'seed': 11, 'updates': 1}
    assert record['progress'] == {'completed': 2, 'current': 2}
    assert record['run']['status'] == 'complete'
    assert record['run']['error'] is None
    for name, path in zip(('train', 'eval', 'dev'), paths):
        assert record['data'][name]['glob'] == str(path)
        assert record['data'][name]['files'] == [str(path.resolve())]
    for index, row in enumerate(rows, 1):
        saved = Path(row['run']['checkpoint'])
        folder = saved.parent / 'manifest' / f'run_{index:04d}'
        assert saved.is_file()
        assert row['run']['index'] == index
        assert row['param_count'] > 0
        assert row['eval']['full']['targets'] == 3
        assert math.isfinite(row['eval']['full']['bpb'])
        assert json.loads((folder / 'model.json').read_text()) == row['model']
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['run']['status'] == 'complete'
        assert manifest['training']['seed'] == row['training']['seed']

def test_sweep_varies_nested_settings(mock_workspace: helpers.MockWorkspace):
    grid = {
        'core': {'dim': [4, 8]}, 'hparams': {'temp': [1]},
        'custom': [{'type': 'tmt0', 'data': {'spread': [2]}}]
    }
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)
    rows = read_rows(output)
    assert [row['model']['core']['dim'] for row in rows] == [4, 8]
    assert [row['model']['hparams']['temp'] for row in rows] == [1.0, 1.0]
    assert [row['model']['custom'] for row in rows] == [[{'type': 'tmt0', 'data': {'spread': 2}}]] * 2
    assert [row['model']['hparams']['opt'] for row in rows] == [helpers.MockConfig().config.dump()['hparams']['opt']] * 2

def test_sweep_candidate_overrides_paths():
    settings = helpers.MockConfig().config
    axes = sweep.validate_grid({'core': {'dim': [8]}, 'custom': [{'type': 'tmt0', 'data': {'spread': [2]}}], 'seed': [22]}, settings)
    assert list(axes) == [('core', 'dim'), ('custom', 'tmt0', 'spread'), ('seed', )]

    index, seed, candidate, *_ = sweep.sweep_candidate(1, 11, list(axes), (8, 2, 22), settings)
    assert (index, seed) == (1, 22)
    assert candidate.core == configs.Core(dim = 8, layers = 1)
    assert candidate.custom == (configs.TMT0Config(spread = 2), )
    assert (candidate.hparams, candidate.modules) == (settings.hparams, settings.modules)

def test_sweep_candidate_block_patterns():
    settings = helpers.MockConfig().config
    grid = {'core': {'layers': [2]}, 'modules': {'block': [['tmt0'], ['tmt0', 'tmt0']]}}
    axes = sweep.validate_grid(grid, settings)
    assert axes[('modules', 'block')] == [['tmt0'], ['tmt0', 'tmt0']]

    candidates = [sweep.sweep_candidate(1, 11, list(axes), (2, block), settings).config for block in axes[('modules', 'block')]]
    assert [candidate.modules.block for candidate in candidates] == [('tmt0', ), ('tmt0', 'tmt0')]
    assert [candidate.stack for candidate in candidates] == [('tmt0', 'tmt0')] * 2

def test_sweep_candidate_whole_number_temperature_is_float():
    settings = helpers.MockConfig().config
    axes = sweep.validate_grid({'hparams': {'temp': [1]}}, settings)
    candidate = sweep.sweep_candidate(1, 11, list(axes), (1, ), settings).config
    assert type(candidate.hparams.temp) is float and candidate.hparams.temp == 1.0

@pytest.mark.parametrize(('opt', 'valid'), [
    ({'lower': [1], 'upper': [2]}, True),
    ({'lower': [50000], 'upper': [45000]}, False),
], ids = ['valid-pair', 'invalid-pair'])
def test_validate_grid_checks_bound_pairs(opt: dict[str, list[int]], valid: bool):
    settings = helpers.MockConfig().config
    grid = {'hparams': {'opt': opt}}
    if valid: sweep.validate_grid(grid, settings)
    else:
        with helpers.fails(texts.CONFIG_BOUNDS()): sweep.validate_grid(grid, settings)

@pytest.mark.parametrize(('error', 'keep_going', 'status'), [
    (OSError, False, 'failed'), (KeyboardInterrupt, False, 'interrupted'), (KeyboardInterrupt, True, 'interrupted')
], ids = ['OSError-failed', 'KeyboardInterrupt-interrupted', 'keep-going'])
def test_sweep_failure_preserves_completed_row(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException], keep_going: bool, status: str
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig())
    output = mock_workspace.get('out')
    calls = []
    def run(candidate, *args):
        calls.append(candidate)
        if len(calls) == 2:
            raise error('injected failure')
        return sweep.SweepRun(SimpleNamespace(count = lambda: 7), output / 'first.safetensors', {'full': {'bpb': 8.0}})
    monkeypatch.setattr(sweep, 'sweep_run', run)
    with pytest.raises(error):
        run_sweep(paths, grid, config, output, keep_going = keep_going)
    record = json.loads((output / 'sweep.json').read_text())
    assert record['run']['status'] == status
    assert record['progress'] == {'completed': 1, 'current': 2}
    assert record['run']['error'] == ({'type': 'OSError', 'msg': 'injected failure'} if error is OSError else None)
    rows = (output / 'results.jsonl').read_bytes()
    assert len(rows.splitlines()) == 1
    assert json.loads(rows)['training']['seed'] == 11

    # neither a folder that holds something nor a file is written over
    mock_workspace.write('file', 'kept')
    for taken in (output, mock_workspace.get('file')):
        with helpers.fails(texts.SWEEP_OUTPUT(taken)): run_sweep(paths, grid, config, taken)

    assert (output / 'results.jsonl').read_bytes() == rows
    assert mock_workspace.read('file') == 'kept'

@pytest.mark.parametrize(('scores', 'winner'), [
    ((math.nan, 9.0), 2), ((math.inf, math.nan), None),
], ids = ['nan-first', 'none-finite'])
def test_sweep_winner_skips_non_finite(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    scores: tuple[float, float], winner: int | None
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig())
    output = mock_workspace.get('out')

    def run(candidate, *args):
        score = {'full': {'bpb': scores[candidate.index - 1]}}
        return sweep.SweepRun(SimpleNamespace(count = lambda: 7), output / 'model.safetensors', score)

    monkeypatch.setattr(sweep, 'sweep_run', run)

    events = []
    best = run_sweep(paths, grid, config, output, callback = events.append)

    assert (best and best['run']['index']) == winner
    assert [event.run.done for event in events if event.warning and event.run] == [i for i, score in enumerate(scores, 1) if not math.isfinite(score)]

def test_sweep_with_bpe(mock_workspace: helpers.MockWorkspace):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    for name in ('train.bin', 'eval.bin', 'dev.bin'): mock_workspace.write(name, b'ababab')
    merges = [(97, 98)]

    best = run_sweep(paths, grid, config, mock_workspace.get('out'), max_bytes = 8, merges = merges)

    loaded, settings = checkpoint.load(best['run']['checkpoint'])
    assert loaded.tokenizer.mergelist() == merges
    assert settings.core.vocab == loaded.tokenizer.size

def test_sweep_preflight_stops_before_training(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    monkeypatch.setitem(BLOCKS, 'narrow', Entry(NarrowOutput, ''))
    monkeypatch.setattr(sweep, 'sweep_run', forbid_call)

    grid = {'modules': {'block': [['tmt0'], ['narrow']]}}
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))

    with helpers.fails(texts.SWEEP_PREFLIGHT(1, 2, '')) as error:
        run_sweep(paths, grid, config, mock_workspace.get('out'))

    assert """2 (modules.block=["narrow"], seed=11): Block 'narrow' (layer 0)""" in error.value.plain()
    assert not mock_workspace.exists('out')

def test_sweep_keep_going_and_resume(mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch):
    mock = helpers.MockConfig(grid = {'seed': [11, 22, 33]})
    paths, grid, config = setup_sweep(mock_workspace, mock)
    output = mock_workspace.get('out')

    original = sweep.sweep_run
    trained = []

    def run(candidate, *args):
        trained.append(candidate.index)
        if candidate.index == 2: raise OSError('injected failure')
        return original(candidate, *args)

    monkeypatch.setattr(sweep, 'sweep_run', run)
    run_sweep(paths, grid, config, output, keep_going = True)

    assert trained == [1, 2, 3]
    assert [row['run']['index'] for row in read_rows(output)] == [1, 3]
    assert read_rows(output, 'failures.jsonl') == [{'index': 2, 'settings': '', 'seed': 22, 'error': {'type': 'OSError', 'msg': 'injected failure'}}]
    assert json.loads((output / 'sweep.json').read_text())['run']['status'] == 'failed'

    # a half-written line is dropped, and only the candidate without a result trains again
    with (output / 'results.jsonl').open('a') as file: file.write('{"run":')
    monkeypatch.setattr(sweep, 'sweep_run', original)

    events = []
    best = run_sweep(paths, grid, config, output, resume = True, callback = events.append)

    assert [row['run']['index'] for row in read_rows(output)] == [1, 3, 2]
    assert {event.run.done for event in events if event.run} == {2}
    assert [event.note for event in events if event.note] == ['Training 1 candidate, 1 training step']
    assert best == min(read_rows(output), key = lambda row: row['eval']['full']['bpb'])
    assert not (output / 'failures.jsonl').exists()

    record = json.loads((output / 'sweep.json').read_text())
    assert record['run']['status'] == 'complete' and record['progress']['completed'] == 3

def test_sweep_resume_matches_rows_to_a_reordered_grid(mock_workspace: helpers.MockWorkspace):
    mock = helpers.MockConfig(grid = {'core': {'dim': [4, 8], 'layers': [1, 2]}})
    paths, grid, config = setup_sweep(mock_workspace, mock)
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    finished = read_rows(output)[:2]
    held = [Path(row['run']['checkpoint']).read_bytes() for row in finished]
    (output / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in (*finished, finished[1])))
    mock_workspace.write(mock_workspace.grid, json.dumps({'core': {'layers': [1, 2], 'dim': [4, 8]}}))

    events = []
    repeated = lambda: [event for event in events if event.warning and 'repeated row' in event.warning]
    sweep.plan_sweep(sweep_settings(paths, grid, config, output), events.append, resume = True)
    assert not repeated()  # a plan removes nothing

    run_sweep(paths, grid, config, output, callback = events.append, resume = True)
    rows = read_rows(output)
    assert len(repeated()) == 1

    settings = [(row['model']['core']['dim'], row['model']['core']['layers']) for row in rows]
    assert sorted(settings) == [(4, 1), (4, 2), (8, 1), (8, 2)]
    assert sorted(row['run']['index'] for row in rows) == [1, 2, 3, 4]

    for row in rows:
        held_core = checkpoint.load(row['run']['checkpoint']).config.core
        assert (held_core.dim, held_core.layers) == (row['model']['core']['dim'], row['model']['core']['layers'])
    assert [Path(row['run']['checkpoint']).read_bytes() for row in finished] == held

@pytest.mark.parametrize(('change', 'named'), [
    ('train', '--data files'), ('dev', '--dev-data files'), ('code', 'the code of tmt0'), ('seed', 'SEED (was 11)'),
    ('steps', '--steps (was 1)'), ('length', '--length (was 4)'), ('bpe', '--bpe'), ('grid', 'GRID'), ('config', 'core.dim (was 4)'),
], ids = ['train', 'dev', 'code', 'seed', 'steps', 'length', 'bpe', 'grid', 'config'])
def test_sweep_resume_names_what_differs(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    change: str, named: str
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = {'core': {'dim': [4]}}))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    monkeypatch.setattr(sweep, 'sweep_run', forbid_call)
    options = {'seed': {'seed': 12}, 'steps': {'updates': 2}, 'length': {'max_bytes': 3},
               'bpe': {'merges': [(97, 98)]}, 'config': {'overrides': ('core.dim=8', )}}

    if change in ('train', 'dev'): mock_workspace.write(f'{change}.bin', b'dcba')
    if change == 'grid': mock_workspace.write(mock_workspace.grid, json.dumps({'core': {'dim': [4, 8]}}))
    if change == 'code':
        original = sweep.environment.source_hash
        monkeypatch.setattr(sweep.environment, 'source_hash', lambda cls: 'sha256:edited' if cls is TMT0Block else original(cls))

    with helpers.fails(texts.SWEEP_DIFFERS(output, [named])) as error:
        run_sweep(paths, grid, config, output, resume = True, **options.get(change, {}))
    assert str(error.value).endswith(named)  # and nothing else

def test_sweep_resumes_a_moved_workspace(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig())
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    mock_workspace.mkdir('moved')
    paths, grid, config, output = (
        [path.rename(mock_workspace.get('moved') / path.name) for path in paths],
        *(path.rename(mock_workspace.get('moved') / path.name) for path in (grid, config, output))
    )
    monkeypatch.setattr(sweep, 'sweep_run', forbid_call)

    events = []
    # the grid lists seeds, so SEED is unused
    best = run_sweep(paths, grid, config, output, seed = 99, resume = True, callback = events.append)
    assert not any(event.note for event in events)  # nothing left to train

    for row in (best, *read_rows(output)):
        saved = Path(row['run']['checkpoint'])
        assert saved.is_relative_to(output.resolve()) and saved.is_file()

def test_sweep_resume_refuses_an_older_record(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    record = json.loads((output / 'sweep.json').read_text())
    del record['environment']
    (output / 'sweep.json').write_text(json.dumps(record))
    monkeypatch.setattr(sweep, 'sweep_run', forbid_call)

    with helpers.fails(texts.SWEEP_OLD(output)):
        run_sweep(paths, grid, config, output, resume = True)

# a value of the wrong type nested inside a record that a resume reads
@pytest.mark.parametrize(('file', 'keys', 'value', 'message'), [
    ('sweep.json', ('environment',), [], texts.VAL_INSTANCE('sweep.json environment', list, dict)),
    ('sweep.json', ('data', 'train', 'files'), [1], texts.VAL_INSTANCE('sweep.json data.train.files', int, str)),
    ('sweep.json', ('intervals', 'log'), 'often', texts.VAL_INSTANCE('sweep.json.intervals.log', str, int)),
    ('results.jsonl', ('eval',), 5, texts.SWEEP_DAMAGED),
    ('results.jsonl', ('run', 'index'), 0, texts.SWEEP_DAMAGED)
], ids = ['environment', 'files', 'interval', 'eval', 'index'])
def test_sweep_resume_names_a_record_with_a_wrong_type(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    file: str, keys: tuple[str, ...], value: Any, message: str | Callable[[Path], str]
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    record = json.loads((output / file).read_text())
    node = record
    for key in keys[:-1]: node = node[key]
    node[keys[-1]] = value
    (output / file).write_text(json.dumps(record) + '\n')
    monkeypatch.setattr(sweep, 'sweep_run', forbid_call)

    if callable(message): message = message(output)
    with helpers.fails(message) as error:
        sweep.recorded_sweep_settings(output)
        run_sweep(paths, grid, config, output, resume = True)
    assert file in str(error.value)
