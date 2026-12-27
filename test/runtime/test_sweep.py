from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tmt.runtime import checkpoint, runtime
from tmt.util.base.errors import TMTError
from tmt.util import configs

def setup_sweep(tmp_path, model_settings, grid):
    config = tmp_path / 'model.json'
    config.write_text(json.dumps(configs.group_config(checkpoint.validate_config(model_settings))))
    grid_path = tmp_path / 'grid.json'
    grid_path.write_text(json.dumps(grid))
    paths = [tmp_path / f'{name}.bin' for name in ('train', 'eval', 'dev')]
    for path in paths:
        path.write_bytes(b'abcd')
    return paths, grid_path, config

def run_sweep(paths, grid, config, output, seed = 11, name = 'run'):
    return runtime.sweep(*(str(path) for path in paths), grid, config, output,
                         name, seed, 1, configs.Intervals(1, 10, 10, 10), configs.Sampling('a', 11, 1), 4)

@pytest.mark.parametrize(('grid', 'message'), [
    ([], 'Expected type dict for Sweep grid'),
    ({'seed': []}, "Expected array which is nonempty for Sweep grid axis 'seed'"),
    ({'seed': [-1]}, 'Sweep grid seed'),
    ({'seed': [2 ** 64]}, 'Sweep grid seed'),
    ({'seed': [True]}, "Expected type int for Sweep grid seed, instead of type bool"),
    ({'tokenizer': [None]}, 'Sweep grid key \\(cannot set tokenizer\\)'),
    ({'dim': [0]}, "Expected positive number > 0 for Config key 'dim'"),
    ({'block': ['missing']}, "unknown key 'missing'"),
    ({'dim': 4}, "Expected type list for Sweep grid axis 'dim'"),
    ({'layer': [1]}, "Sweep grid key 'layer' is not a valid model setting"),
], ids = ['list', 'empty-axis', 'seed-low', 'seed-high', 'seed-bool', 'tokenizer', 'dim-zero', 'unknown-block', 'axis-scalar', 'misspelled'])
def test_sweep_invalid_grid_precedes_data_and_output(tmp_path, model_settings, monkeypatch: pytest.MonkeyPatch, forbid_call, grid, message):
    paths, grid_path, config = setup_sweep(tmp_path, model_settings, grid)
    monkeypatch.setattr(runtime.checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(TMTError, match = message):
        run_sweep(paths, grid_path, config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()

@pytest.mark.parametrize('name', ['', '.', '..', '../esc', 'a/b', 'a\\b'],
                         ids = ['empty', 'dot', 'dot-dot', 'parent', 'slash', 'backslash'])
def test_sweep_invalid_name_precedes_file_access(tmp_path, monkeypatch: pytest.MonkeyPatch, forbid_call, name):
    monkeypatch.setattr(runtime.checkpoint, 'load_config', forbid_call)
    with pytest.raises(TMTError, match = 'Received invalid filename:'):
        run_sweep(['missing'] * 3, 'missing', 'missing', tmp_path / 'sweeps' / 'out', name = name)
    assert not any(tmp_path.iterdir())

@pytest.mark.parametrize('seed', [-1, 2 ** 64])
def test_sweep_invalid_seed_precedes_file_access(tmp_path, monkeypatch: pytest.MonkeyPatch, forbid_call, seed):
    monkeypatch.setattr(runtime.checkpoint, 'load_config', forbid_call)
    with pytest.raises(TMTError):
        run_sweep(['missing'] * 3, 'missing', 'missing', tmp_path / 'out', seed)
    assert not (tmp_path / 'out').exists()

@pytest.mark.parametrize('index', [1, 2])
def test_sweep_missing_held_out_data_precedes_output(tmp_path, model_settings, index):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11]})
    paths[index] = tmp_path / 'missing'
    with pytest.raises(TMTError):
        run_sweep(paths, grid, config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()

def test_sweep_runs_grid_and_records_results(tmp_path, model_settings):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11, 22]})
    output = tmp_path / 'out'
    best = run_sweep(paths, grid, config, output)
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
    assert [row['training']['seed'] for row in rows] == [11, 22]
    assert best == min(rows, key = lambda row: row['eval']['full']['bpb'])
    record = json.loads((output / 'sweep.json').read_text())
    assert record['grid'] == {'seed': [11, 22]}
    assert record['model'] == configs.group_config(checkpoint.validate_config(model_settings))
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

def test_sweep_varies_list_settings(tmp_path, model_settings):
    settings = {**model_settings, 'probe': (1, 2)}
    paths, grid, config = setup_sweep(tmp_path, settings, {'lr': [[1, 2, 0.001], [1, 3, 0.002]], 'probe': [[3, 4]]})
    output = tmp_path / 'out'
    run_sweep(paths, grid, config, output)
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
    assert [row['model']['hparams']['opt'] for row in rows] == [
        {'lower': 1, 'upper': 2, 'rate': 0.001}, {'lower': 1, 'upper': 3, 'rate': 0.002},
    ]
    assert [row['model']['custom'] for row in rows] == [{'probe': [3, 4]}] * 2

def test_sweep_candidate_tuplifies_list_values(model_settings):
    config = {**checkpoint.validate_config(model_settings), 'probe': (1, 2)}
    runtime.validate_grid({'lr': [[1, 2, 0.001]], 'probe': [[3, 4]]}, config)
    index, seed, candidate = runtime.sweep_candidate(1, 11, ['lr', 'probe', 'seed'], ([1, 2, 0.001], [3, 4], 22), config)
    assert (index, seed) == (1, 22)
    # a tuple never equals a list, so this also checks that JSON lists became tuples
    assert candidate == {**config, 'lr': (1, 2, 0.001), 'probe': (3, 4)}

def test_sweep_candidate_whole_number_temperature_is_float(model_settings):
    config = checkpoint.validate_config(model_settings)
    runtime.validate_grid({'temp': [1]}, config)
    candidate = runtime.sweep_candidate(1, 11, ['temp'], (1, ), config).config
    assert type(candidate['temp']) is float and candidate['temp'] == 1.0

@pytest.mark.parametrize(('error', 'status'), [(OSError, 'failed'), (KeyboardInterrupt, 'interrupted')])
def test_sweep_failure_preserves_completed_row(tmp_path, model_settings, monkeypatch: pytest.MonkeyPatch, error, status):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11, 22]})
    output = tmp_path / 'out'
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
