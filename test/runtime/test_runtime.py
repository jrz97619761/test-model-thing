from __future__ import annotations
import helpers.util as helpers

from tmt.runtime.checkpoint import DummyByteFiles
from tmt.util.configs import Intervals, Sampling
from tmt.runtime.runtime import run_manifest, sweep_manifest

INTERVALS = Intervals(5, 10, 15, 20)
SAMPLING = Sampling('The ', 11, 8)
MOCK = helpers.MockConfig()

def test_run_manifest():
    train_files = DummyByteFiles('data/train/**')
    eval_files = DummyByteFiles('data/eval/**')

    record = run_manifest(
        MOCK.config, train_files, eval_files,
        11, 7, [], 0, False, INTERVALS, SAMPLING, 1024,
        0, 0, 0, 'Start Time', 'runs/run/model.safetensors', 'running', '', '', 42, None, {'tmt': '1'}
    )

    assert record == {
        'model': MOCK.config.dump(),
        'param_count': 42,
        'tokenizer': None,
        'environment': {'tmt': '1'},
        'data': {
            'train': {'glob': 'data/train/**', 'files': []},
            'eval': {'glob': 'data/eval/**', 'files': [], 'max_bytes': 1024}
        },
        'training': {'seed': 11, 'init_seed': 7, 'lineage': [], 'updates': 0, 'resume': False},
        'intervals': {'log': 5, 'save': 10, 'eval': 15, 'sample': 20},
        'sampling': {'prompt': 'The ', 'seed': 11, 'length': 8},
        'progress': {'completed': 0, 'opt': {'initial': 0, 'current': 0}},
        'run': {
            'start': 'Start Time',
            'checkpoint': 'runs/run/model.safetensors',
            'status': 'running',
            'error': None
        }
    }

def test_sweep_manifest():
    train_files = DummyByteFiles('data/train/**')
    eval_files = DummyByteFiles('data/eval/**')
    dev_files = DummyByteFiles('data/dev/**')

    record = sweep_manifest(
        MOCK.config, MOCK.grid, train_files, eval_files, dev_files,
        11, 0, INTERVALS, SAMPLING, 1024,
        0, 0, 'Start Time', 'running', '', '', 'model', None, {'tmt': '1'}
    )

    assert record == {
        'environment': {'tmt': '1'},
        'name': 'model',
        'tokenizer': None,
        'model': MOCK.config.dump(),
        'grid': MOCK.grid,
        'data': {
            'train': {'glob': 'data/train/**', 'files': []},
            'eval': {'glob': 'data/eval/**', 'files': [], 'max_bytes': 1024},
            'dev': {'glob': 'data/dev/**', 'files': [], 'max_bytes': 1024}
        },
        'training': {'seed': 11, 'updates': 0},
        'intervals': {'log': 5, 'save': 10, 'eval': 15, 'sample': 20},
        'sampling': {'prompt': 'The ', 'seed': 11, 'length': 8},
        'progress': {'completed': 0, 'current': 0},
        'run': {
            'start': 'Start Time',
            'status': 'running',
            'error': None
        }
    }
