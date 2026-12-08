from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tmt.runtime import checkpoint, runtime
from tmt.util.validation import ValidationError

def setup_sweep(tmp_path, model_settings, grid):
    config = tmp_path / 'model.json'
    config.write_text(json.dumps(checkpoint.group_config(model_settings)))
    grid_path = tmp_path / 'grid.json'
    grid_path.write_text(json.dumps(grid))
    paths = [tmp_path / f'{name}.bin' for name in ('train', 'eval', 'dev')]
    for path in paths:
        path.write_bytes(b'abcd')
    return paths, grid_path, config

def run_sweep(paths, grid, config, output, seed = 11):
    return runtime.sweep(*(str(path) for path in paths), grid, config, output,
                         'run', seed, 1, (1, 10, 10, 10), ('a', 11, 1), 4)

@pytest.mark.parametrize('grid', [[], {'seed': []}, {'seed': [-1]},
                                 {'seed': [2 ** 64]}, {'tokenizer': [None]},
                                 {'dim': [0]}, {'block': ['missing']}, {'dim': 4},
                                 {'lr': [[1, 2]]}, {'lr': [[1, 2, 0.1, 3]]}, {'lr': [5]},
                                 {'tie': [False, 1]}])
def test_sweep_invalid_grid_precedes_data_and_output(tmp_path, model_settings, monkeypatch, forbid_call, grid):
    paths, grid_path, config = setup_sweep(tmp_path, model_settings, grid)
    monkeypatch.setattr(runtime.checkpoint, 'ByteFiles', forbid_call)
    with pytest.raises(ValidationError):
        run_sweep(paths, grid_path, config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()

def test_sweep_invalid_base_config_precedes_output(tmp_path, model_settings):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11]})
    grouped = json.loads(config.read_text())
    config.write_text(json.dumps({**grouped, 'custom': {**grouped.get('custom', {}), 'tie': 1}}))
    with pytest.raises(ValidationError, match = "config key 'tie'"):
        run_sweep(paths, grid, config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()

class UnbatchedBlock(runtime.blocks.Block): pass

@pytest.mark.parametrize('grid', [{'block': ['tmt0', 'unbatched']}, {'seed': [11]}], ids = ['grid', 'base'])
def test_batched_sweep_rejects_unsupported_block_before_output(tmp_path, model_settings, monkeypatch, grid):
    monkeypatch.setitem(runtime.blocks.BLOCKS, 'unbatched', UnbatchedBlock)
    settings = model_settings if 'block' in grid else {**model_settings, 'block': 'unbatched'}
    paths, grid_path, config = setup_sweep(tmp_path, settings, grid)
    with pytest.raises(ValidationError, match = 'block UnbatchedBlock does not support batched training'):
        runtime.sweep(*(str(path) for path in paths), grid_path, config, tmp_path / 'out',
                      'run', 11, 1, (1, 10, 10, 10), ('a', 11, 1), 4, batch = 2)
    assert not (tmp_path / 'out').exists()

@pytest.mark.parametrize('seed', [-1, 2 ** 64])
def test_sweep_invalid_seed_precedes_file_access(tmp_path, monkeypatch, forbid_call, seed):
    monkeypatch.setattr(runtime.checkpoint, 'load_config', forbid_call)
    with pytest.raises(ValidationError):
        run_sweep(['missing'] * 3, 'missing', 'missing', tmp_path / 'out', seed)
    assert not (tmp_path / 'out').exists()

@pytest.mark.parametrize('index', [1, 2])
def test_sweep_missing_held_out_data_precedes_output(tmp_path, model_settings, index):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11]})
    paths[index] = tmp_path / 'missing'
    with pytest.raises(ValidationError):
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
    assert record['model'] == checkpoint.group_config(model_settings)
    assert record['training'] == {'seed': 11, 'updates': 1, 'batch': 1}
    assert [row['training']['batch'] for row in rows] == [1, 1]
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

@pytest.mark.parametrize(('error', 'status'), [(OSError, 'failed'), (KeyboardInterrupt, 'interrupted')])
def test_sweep_failure_preserves_completed_row(tmp_path, model_settings, monkeypatch, error, status):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11, 22]})
    output = tmp_path / 'out'
    calls = []
    def run(candidate, *args):
        calls.append(candidate)
        if len(calls) == 2:
            raise error('injected failure')
        return SimpleNamespace(count = lambda: 7), output / 'first.safetensors', {'full': {'bpb': 8.0}}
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
    with pytest.raises(ValidationError, match = 'not empty'):
        run_sweep(paths, grid, config, output)
    assert (output / 'results.jsonl').read_bytes() == rows

@pytest.mark.parametrize('name', ['', '.', '..', 'ABS', 'nested/x', 'nested\\x'],
                         ids = ['empty', 'dot', 'dotdot', 'absolute', 'slash', 'backslash'])
def test_sweep_rejects_path_names_before_output(tmp_path, model_settings, name):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11]})
    old = tmp_path / 'outside_0001.safetensors'
    old.write_bytes(b'old data')
    name = str(tmp_path / 'outside') if name == 'ABS' else name
    with pytest.raises(ValidationError, match = 'valid file or folder name'):
        runtime.sweep(*(str(path) for path in paths), grid, config, tmp_path / 'out',
                      name, 11, 1, (1, 10, 10, 10), ('a', 11, 1), 4)
    assert not (tmp_path / 'out').exists()
    assert old.read_bytes() == b'old data'

def test_sweep_candidates_use_frozen_selection(tmp_path, model_settings):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'a').write_bytes(b'abcd')
    (tmp_path / 'grid.json').write_text(json.dumps({'seed': [11, 22]}))
    (tmp_path / 'model.json').write_text(json.dumps(checkpoint.group_config(model_settings)))
    held = tmp_path / 'held.bin'
    held.write_bytes(b'abcd')
    out = data / 'out'
    runtime.sweep(str(data / '**'), str(held), str(held), tmp_path / 'grid.json', tmp_path / 'model.json',
                  out, 'run', 11, 1, (1, 10, 10, 10), ('a', 11, 1), 4)
    record = json.loads((out / 'sweep.json').read_text())['data']['train']['files']
    assert record == [str((data / 'a').resolve())] or str((data / 'a').resolve()) in record
    assert not any('out' in Path(f).relative_to(data.resolve()).parts for f in record if Path(f).is_file())
    for index in (1, 2):
        run = json.loads((out / f'run_{index:04d}/manifest/run_{index:04d}/manifest.json').read_text())
        assert sorted(run['data']['train']['files']) == sorted(record)

@pytest.mark.parametrize('target', ['eval', 'dev'])
def test_sweep_rejects_held_out_without_targets_before_output(tmp_path, model_settings, target):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'seed': [11]})
    paths[('train', 'eval', 'dev').index(target)].write_bytes(b'x')
    with pytest.raises(ValidationError, match = 'at least 1 byte pair'):
        run_sweep(paths, grid, config, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()

def test_sweep_trains_with_lr_axis(tmp_path, model_settings):
    paths, grid, config = setup_sweep(tmp_path, model_settings, {'lr': [[10, 20, 0.001]]})
    runtime.validate_grid({'lr': [[10, 20, 0.001]]}, model_settings)
    output = tmp_path / 'out'
    run_sweep(paths, grid, config, output)
    row = json.loads((output / 'results.jsonl').read_text().splitlines()[0])
    assert row['model']['hparams']['opt'] == {'lower': 10, 'upper': 20, 'rate': 0.001}
    _, saved = checkpoint.load(next(output.rglob('*.safetensors')))
    assert saved['lr'] == (10, 20, 0.001)
    assert json.loads((output / 'sweep.json').read_text())['grid'] == {'lr': [[10, 20, 0.001]]}
