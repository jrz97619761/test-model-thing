'''The command lines the CLI tests share, and changes to the records they leave.'''
from __future__ import annotations

import json
from collections.abc import Callable

import helpers.util as helpers

INTERVALS = (100, 500, 1000, 500)
SAMPLE = ('The ', 11, 256)
LONG = 'long' * 30
COLA = 'toy\t1\t\tWe run.\n'

TRAIN_START = ('train', 'start', 'model.json', '11', '--data', 'train.bin', '--eval-data', 'eval.bin')

SWEEP = (
    'sweep', 'grid.json', 'model.json', 'out', '7', '--steps', '1',
    '--data', 'train.bin', '--eval-data', 'eval.bin', '--dev-data', 'dev.bin'
)

# a later flag wins, so extra ones can replace these

def start_run(run_cli: helpers.CLIFixture, name: str, seed: str, *extra: str) -> helpers.CLIResult:
    result = run_cli(
        'train', 'start', 'model.json', seed, '--run', name, '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2', *extra
    )
    assert result.zero(), result.stderr

    return result

def start_sweep(run_cli: helpers.CLIFixture, output: str, *extra: str) -> helpers.CLIResult:
    result = run_cli(*(output if part == 'out' else part for part in SWEEP), *extra)
    assert result.zero(), result.stderr

    return result

# records

def change_json(workspace: helpers.MockWorkspace, path: str, change: Callable[[dict], object]) -> None:
    record = json.loads(workspace.read(path))
    change(record)
    workspace.write(path, json.dumps(record))

def change_log(workspace: helpers.MockWorkspace, path: str, key: str, value: object) -> None:
    rows = [{**json.loads(line), key: value} for line in workspace.read(path).splitlines()]
    workspace.write(path, ''.join(json.dumps(row) + '\n' for row in rows))
