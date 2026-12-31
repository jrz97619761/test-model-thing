from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

import helpers.util as helpers

from tmt.model.blocks import BLOCKS, TMT0Block, FwdOutput
from tmt.runtime import checkpoint, runtime
from tmt.util.base import types
from tmt.util.base.types import Entry
from tmt.util.base.errors import TMTError
from tmt.util import configs, progress

def setup_sweep(workspace: helpers.MockWorkspace, mock: helpers.MockConfig) -> tuple[list[Path], Path, Path]:
    workspace.write(workspace.config, json.dumps(checkpoint.validate_config(mock.config).dump()))
    workspace.write(workspace.grid, json.dumps(mock.grid))

    names = [f'{name}.bin' for name in ('train', 'eval', 'dev')]
    for name in names: workspace.write(name, b'abcd')

    return [workspace.get(name) for name in names], workspace.get(workspace.grid), workspace.get(workspace.config)

def run_sweep(
    paths: list[types.FilePath], grid: types.FilePath, config: types.FilePath, output: Path,
    seed: int = 11, name: str = 'run', callback: progress.Callback = progress.ignore,
    updates: int = 1, max_bytes: int = 4, **options: Any
) -> dict[str, Any]:
    return runtime.sweep(
        *(str(path) for path in paths), grid, config, output,
        name, seed, updates, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), max_bytes, callback, **options
    )

def read_rows(output: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]

@pytest.mark.parametrize(('grid', 'message'), [
    ([], 'Expected type dict for sweep grid'),
    ({'seed': []}, "sweep grid axis 'seed' must be nonempty"),
    ({'seed': [-1]}, 'Sweep grid seed'),
    ({'seed': [2 ** 64]}, 'Sweep grid seed'),
    ({'seed': [True]}, "Expected type int for Sweep grid seed, instead of type bool"),
    ({'tokenizer': [None]}, 'sweep grid key \'tokenizer\' is not a model setting'),
    ({'core': {'dim': [0]}}, "Expected positive number > 0 for config.core.dim"),
    ({'modules': {'block': [['missing']]}}, "unknown key 'missing'"),
    ({'modules': {'block': ['tmt0']}}, "axis 'modules\\.block' should hold lists, one per candidate"),
    ({'modules': {'block': [['tmt0', 'tmt0']]}}, 'config\\.core\\.layers \\(1\\) should be a multiple of the length of config\\.modules\\.block \\(2\\)'),
    ({'core': {'dim': 4}}, "Expected type list for sweep grid axis 'core.dim'"),
    ({'core': [4]}, "Expected type dict for sweep grid section 'core'"),
    ({'core': {'layer': [1]}}, "sweep grid key 'core\\.layer' is not a model setting"),
    ({'dim': [4]}, "sweep grid key 'dim' is not a model setting"),
    ({'custom': [{'type': 'tmt0', 'data': {'spred': [1]}}]}, "sweep grid key 'custom\\.tmt0\\.spred' is not a model setting"),
    ({'custom': [{'type': 'other', 'data': {}}]}, "type 'other' is not in the base config"),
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
    monkeypatch.setattr(runtime.checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(TMTError, match = message):
        run_sweep(paths, grid_path, config, mock_workspace.get('out'))
    assert not mock_workspace.exists('out')

@pytest.mark.parametrize('name', ['', '.', '..', '../esc', 'a/b', 'a\\b'],
                         ids = ['empty', 'dot', 'dot-dot', 'parent', 'slash', 'backslash'])
def test_sweep_invalid_name_precedes_file_access(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    name: str
):
    monkeypatch.setattr(runtime.checkpoint, 'load_config', forbid_call)
    with pytest.raises(TMTError, match = 'Received invalid filename:'):
        run_sweep(['missing'] * 3, 'missing', 'missing', mock_workspace.get('sweeps/out'), name = name)
    assert not any(mock_workspace.iterdir())

@pytest.mark.parametrize('seed', [-1, 2 ** 64])
def test_sweep_invalid_seed_precedes_file_access(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: int
):
    monkeypatch.setattr(runtime.checkpoint, 'load_config', forbid_call)
    with pytest.raises(TMTError):
        run_sweep(['missing'] * 3, 'missing', 'missing', mock_workspace.get('out'), seed)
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
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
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
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
    assert [row['model']['core']['dim'] for row in rows] == [4, 8]
    assert [row['model']['hparams']['temp'] for row in rows] == [1.0, 1.0]
    assert [row['model']['custom'] for row in rows] == [[{'type': 'tmt0', 'data': {'spread': 2}}]] * 2
    assert [row['model']['hparams']['opt'] for row in rows] == [helpers.MockConfig().config.dump()['hparams']['opt']] * 2

def test_sweep_candidate_overrides_paths():
    settings = helpers.MockConfig().config
    axes = runtime.validate_grid({'core': {'dim': [8]}, 'custom': [{'type': 'tmt0', 'data': {'spread': [2]}}], 'seed': [22]}, settings)
    assert list(axes) == [('core', 'dim'), ('custom', 'tmt0', 'spread'), ('seed', )]

    index, seed, candidate = runtime.sweep_candidate(1, 11, list(axes), (8, 2, 22), settings)
    assert (index, seed) == (1, 22)
    assert candidate.core == configs.Core(dim = 8, layers = 1)
    assert candidate.custom == (configs.TMT0Config(spread = 2), )
    assert (candidate.hparams, candidate.modules) == (settings.hparams, settings.modules)

def test_sweep_candidate_block_patterns():
    settings = helpers.MockConfig().config
    grid = {'core': {'layers': [2]}, 'modules': {'block': [['tmt0'], ['tmt0', 'tmt0']]}}
    axes = runtime.validate_grid(grid, settings)
    assert axes[('modules', 'block')] == [['tmt0'], ['tmt0', 'tmt0']]

    candidates = [runtime.sweep_candidate(1, 11, list(axes), (2, block), settings).config for block in axes[('modules', 'block')]]
    assert [candidate.modules.block for candidate in candidates] == [('tmt0', ), ('tmt0', 'tmt0')]
    assert [candidate.stack for candidate in candidates] == [('tmt0', 'tmt0')] * 2

def test_sweep_candidate_whole_number_temperature_is_float():
    settings = helpers.MockConfig().config
    axes = runtime.validate_grid({'hparams': {'temp': [1]}}, settings)
    candidate = runtime.sweep_candidate(1, 11, list(axes), (1, ), settings).config
    assert type(candidate.hparams.temp) is float and candidate.hparams.temp == 1.0

@pytest.mark.parametrize(('opt', 'valid'), [
    ({'lower': [1], 'upper': [2]}, True),
    ({'lower': [50000], 'upper': [45000]}, False),
], ids = ['valid-pair', 'invalid-pair'])
def test_validate_grid_checks_bound_pairs(opt: dict[str, list[int]], valid: bool):
    settings = helpers.MockConfig().config
    grid = {'hparams': {'opt': opt}}
    if valid: runtime.validate_grid(grid, settings)
    else:
        with pytest.raises(TMTError, match = 'upper should be above'): runtime.validate_grid(grid, settings)

@pytest.mark.parametrize(('error', 'status'), [(OSError, 'failed'), (KeyboardInterrupt, 'interrupted')])
def test_sweep_failure_preserves_completed_row(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException], status: str
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig())
    output = mock_workspace.get('out')
    calls = []
    def run(candidate, *args):
        calls.append(candidate)
        if len(calls) == 2:
            raise error('injected failure')
        return runtime.SweepRun(SimpleNamespace(count = lambda: 7), output / 'first.safetensors', {'full': {'bpb': 8.0}})
    monkeypatch.setattr(runtime, 'sweep_run', run)
    with pytest.raises(error):
        run_sweep(paths, grid, config, output)
    record = json.loads((output / 'sweep.json').read_text())
    assert record['run']['status'] == status
    assert record['progress'] == {'completed': 1, 'current': 2}
    assert record['run']['error'] == ({'type': 'OSError', 'msg': 'injected failure'} if error is OSError else None)
    rows = (output / 'results.jsonl').read_bytes()
    assert len(rows.splitlines()) == 1
    assert json.loads(rows)['training']['seed'] == 11
    with pytest.raises(TMTError, match = 'Received nonempty directory:'):
        run_sweep(paths, grid, config, output)
    assert (output / 'results.jsonl').read_bytes() == rows

def test_sweep_progress(mock_workspace: helpers.MockWorkspace):
    grid = {'seed': [11, 22], 'core': {'dim': [4, 8]}}
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))

    events = []
    best = run_sweep(paths, grid, config, mock_workspace.get('out'), callback = events.append)
    quiet = run_sweep(paths, grid, config, mock_workspace.get('quiet'))
    assert best['eval'] == quiet['eval']

    assert [event.count.done for event in events if event.phase == 'preflight'] == [0, 1, 2, 3]
    events = [event for event in events if event.run]

    for index in range(1, 5):
        candidate = [event for event in events if event.run == progress.Count('run', index, 4)]

        # candidates run one after the other
        assert events[:len(candidate)] == candidate
        events = events[len(candidate):]

        assert candidate[0].phase == 'loading'
        assert [event.count.done for event in candidate if event.count and event.phase is None] == [0, 1]
        assert (candidate[-1].phase, candidate[-1].part) == ('scoring', progress.Count('target', 3, 3))

    assert not events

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
        return runtime.SweepRun(SimpleNamespace(count = lambda: 7), output / 'model.safetensors', score)

    monkeypatch.setattr(runtime, 'sweep_run', run)

    events = []
    best = run_sweep(paths, grid, config, output, callback = events.append)

    assert (best and best['run']['index']) == winner
    assert [event.run.done for event in events if event.warning and event.run] == [i for i, score in enumerate(scores, 1) if not math.isfinite(score)]

def test_sweep_with_bpe(mock_workspace: helpers.MockWorkspace):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    for name in ('train.bin', 'eval.bin', 'dev.bin'): mock_workspace.write(name, b'ababab')
    merges = [(97, 98)]

    best = runtime.sweep(
        *map(str, paths), grid, config, mock_workspace.get('out'),
        'run', 11, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), 8, merges = merges
    )

    loaded, settings = checkpoint.load(best['run']['checkpoint'])
    assert loaded.tokenizer.mergelist() == merges
    assert settings.core.vocab == loaded.tokenizer.size

def test_sweep_preflight_stops_before_training(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    class Narrow(TMT0Block):
        def __call__(self, inputs, probe):
            x, states, saved = super().__call__(inputs, probe)
            return FwdOutput(x[:2], states, saved)

    monkeypatch.setitem(BLOCKS, 'narrow', Entry(Narrow, ''))
    monkeypatch.setattr(runtime, 'sweep_run', forbid_call)

    grid = {'modules': {'block': [['tmt0'], ['narrow']]}}
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))

    with pytest.raises(TMTError, match = 'preflight failed for 1 of 2') as error:
        run_sweep(paths, grid, config, mock_workspace.get('out'))

    assert """2 (modules.block=["narrow"], seed=11): Block 'narrow' (layer 0)""" in error.value.plain()
    assert not mock_workspace.exists('out')

@pytest.mark.parametrize(('value', 'warning'), [
    ('loss', 'Loss is nan'), ('gradient', 'Gradient of blocks.0.decay is not finite')
], ids = ['loss', 'gradient'])
def test_sweep_preflight_only_warns_about_non_finite_values(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, value: str, warning: str
):
    class Diverges(TMT0Block):
        def __call__(self, inputs, probe):
            x, states, saved = super().__call__(inputs, probe)
            return FwdOutput(x * mx.nan if value == 'loss' else x, states, saved)

        def grads(self, inputs, grads, probegrad):
            output = super().grads(inputs, grads, probegrad)
            if value == 'gradient': output.grads['decay'] = output.grads['decay'] + mx.nan
            return output

    monkeypatch.setitem(BLOCKS, 'diverges', Entry(Diverges, ''))

    grid = {'modules': {'block': [['tmt0'], ['diverges']]}}
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = grid))
    events = []

    run_sweep(paths, grid, config, mock_workspace.get('out'), callback = events.append)

    warned, = [event.warning for event in events if event.warning and 'preflight' in event.warning]
    assert 'diverges' in warned and warned.endswith(warning)
    assert [row['run']['index'] for row in read_rows(mock_workspace.get('out'))] == [1, 2]

def test_sweep_keep_going_and_resume(mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch):
    mock = helpers.MockConfig(grid = {'seed': [11, 22, 33]})
    paths, grid, config = setup_sweep(mock_workspace, mock)
    output = mock_workspace.get('out')

    def sweep(**options):
        return runtime.sweep(
            *map(str, paths), grid, config, output,
            'run', 11, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), 4, **options
        )

    original = runtime.sweep_run
    trained = []

    def run(candidate, *args):
        trained.append(candidate.index)
        if candidate.index == 2: raise OSError('injected failure')
        return original(candidate, *args)

    def table(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (output / name).read_text().splitlines()]

    monkeypatch.setattr(runtime, 'sweep_run', run)
    sweep(keep_going = True)

    assert trained == [1, 2, 3]
    assert [row['run']['index'] for row in table('results.jsonl')] == [1, 3]
    assert table('failures.jsonl') == [{'index': 2, 'settings': '', 'seed': 22, 'error': {'type': 'OSError', 'msg': 'injected failure'}}]
    assert json.loads((output / 'sweep.json').read_text())['run']['status'] == 'failed'

    # a half-written line is dropped, and only the candidate without a result trains again
    with (output / 'results.jsonl').open('a') as file: file.write('{"run":')
    monkeypatch.setattr(runtime, 'sweep_run', original)

    events = []
    best = sweep(resume = True, callback = events.append)

    assert [row['run']['index'] for row in table('results.jsonl')] == [1, 3, 2]
    assert {event.run.done for event in events if event.run} == {2}
    assert best == min(table('results.jsonl'), key = lambda row: row['eval']['full']['bpb'])
    assert not (output / 'failures.jsonl').exists()

    record = json.loads((output / 'sweep.json').read_text())
    assert record['run']['status'] == 'complete' and record['progress']['completed'] == 3

def test_sweep_resume_refuses_other_settings(mock_workspace: helpers.MockWorkspace):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    with pytest.raises(TMTError, match = r'these differ: core\.dim \(was 4\)'):
        runtime.sweep(
            *map(str, paths), grid, config, output,
            'run', 11, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), 4,
            overrides = ['core.dim=8'], resume = True
        )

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
    runtime.plan_sweep(
        *map(str, paths), grid, config, output, 'run', 11, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1),
        4, events.append, resume = True
    )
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
    ('train', '--data files'), ('eval', '--eval-data files'), ('dev', '--dev-data files'), ('code', 'the code of tmt0'),
    ('seed', 'SEED (was 11)'), ('steps', '--steps (was 1)'), ('time-limit', '--time-limit (was unset)'),
    ('length', '--length (was 4)'), ('name', '--name (was run)'), ('bpe', '--bpe'), ('grid', 'GRID'),
], ids = ['train', 'eval', 'dev', 'code', 'seed', 'steps', 'time-limit', 'length', 'name', 'bpe', 'grid'])
def test_sweep_resume_names_what_differs(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    change: str, named: str
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig(grid = {'core': {'dim': [4]}}))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    monkeypatch.setattr(runtime, 'sweep_run', forbid_call)
    options = {'seed': {'seed': 12}, 'steps': {'updates': 2}, 'time-limit': {'time_limit': 100.0},
               'length': {'max_bytes': 3}, 'name': {'name': 'other'}, 'bpe': {'merges': [(97, 98)]}}

    if change in ('train', 'eval', 'dev'): mock_workspace.write(f'{change}.bin', b'dcba')
    if change == 'grid': mock_workspace.write(mock_workspace.grid, json.dumps({'core': {'dim': [4, 8]}}))
    if change == 'code':
        original = runtime.environment.source_hash
        monkeypatch.setattr(runtime.environment, 'source_hash', lambda cls: 'sha256:edited' if cls is TMT0Block else original(cls))

    with pytest.raises(TMTError, match = f'these differ: {re.escape(named)}$'):
        run_sweep(paths, grid, config, output, resume = True, **options.get(change, {}))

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
    monkeypatch.setattr(runtime, 'sweep_run', forbid_call)

    best = run_sweep(paths, grid, config, output, seed = 99, resume = True)  # the grid lists seeds, so SEED is unused

    for row in (best, *read_rows(output)):
        saved = Path(row['run']['checkpoint'])
        assert saved.is_relative_to(output.resolve()) and saved.is_file()

@pytest.mark.parametrize('missing', ['name', 'environment'])
def test_sweep_resume_refuses_an_older_record(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    missing: str
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    record = json.loads((output / 'sweep.json').read_text())
    del record[missing]
    (output / 'sweep.json').write_text(json.dumps(record))
    monkeypatch.setattr(runtime, 'sweep_run', forbid_call)

    with pytest.raises(TMTError, match = 'made by an older tmt'):
        run_sweep(paths, grid, config, output, resume = True)

# a value of the wrong type nested inside a record that a resume reads
@pytest.mark.parametrize(('file', 'keys', 'value'), [
    ('sweep.json', ('model', 'custom'), [1]),
    ('sweep.json', ('model', 'custom'), 1),
    ('sweep.json', ('environment',), []),
    ('sweep.json', ('environment', 'sources'), [1]),
    ('sweep.json', ('environment', 'data'), [1]),
    ('sweep.json', ('data', 'train', 'files'), [1]),
    ('sweep.json', ('data', 'dev', 'files'), ['unhashed']),
    ('sweep.json', ('intervals', 'log'), 'often'),
    ('sweep.json', ('sampling', 'prompt'), ['a']),
    ('results.jsonl', ('eval',), 5),
    ('results.jsonl', ('eval', 'full'), [1]),
    ('results.jsonl', ('eval', 'full', 'bpb'), '8'),
    ('results.jsonl', ('run', 'index'), 0)
])
def test_sweep_resume_names_a_record_with_a_wrong_type(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    file: str, keys: tuple[str, ...], value: Any
):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)

    record = json.loads((output / file).read_text())
    node = record
    for key in keys[:-1]: node = node[key]
    node[keys[-1]] = value
    (output / file).write_text(json.dumps(record) + '\n')
    monkeypatch.setattr(runtime, 'sweep_run', forbid_call)

    with pytest.raises(TMTError, match = file):
        runtime.recorded_sweep_settings(output)
        run_sweep(paths, grid, config, output, resume = True)

@pytest.mark.parametrize('contents', ['{', '{}'], ids = ['json', 'keys'])
def test_sweep_resume_damaged_record(mock_workspace: helpers.MockWorkspace, contents: str):
    paths, grid, config = setup_sweep(mock_workspace, helpers.MockConfig().seeds([11]))
    output = mock_workspace.get('out')
    run_sweep(paths, grid, config, output)
    (output / 'sweep.json').write_text(contents)

    with pytest.raises(TMTError, match = 'sweep.json') as error:
        run_sweep(paths, grid, config, output, resume = True)

    assert error.value.__cause__ is None  # no traceback
