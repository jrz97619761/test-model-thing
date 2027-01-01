from __future__ import annotations
import itertools
import json
import math
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import helpers.util as helpers
from helpers.blocks import Changed
from helpers.cli import SWEEP, change_json, change_log, start_run, start_sweep

from tmt.model.blocks import BLOCKS
from tmt.util import files
from tmt.util.base import texts
from tmt.util.base.types import Entry

from tmt.runtime import runtime

## comparing ##

@pytest.fixture
def trained_runs(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture) -> helpers.MockWorkspace:
    for name, extra in (('a', ()), ('b', ('--steps', '1', '--length', '3'))): start_run(run_cli, name, '11', *extra)

    return base_workspace

def test_runs_compares_what_differs(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli('runs', '--sort', 'step', '--format', 'markdown')
    assert result.zero(), result.stderr

    header, _, *rows, _, note = result.stdout.splitlines()
    assert [cell.strip() for cell in header.split('|')[1:-1]] == ['run', 'status', 'step', 'params', 'eval bpb', 'best', 'upd/s']
    assert [row.split('|')[1].strip() for row in rows] == ['runs/b', 'runs/a']

    # the two runs scored different byte budgets
    assert [row.split('|')[5].strip().endswith('*') for row in rows].count(True) == 1
    assert note.startswith('* measured on different data')

def test_runs_json_says_what_the_table_marks(
    trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    with monkeypatch.context() as patch:
        patch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))
        start_run(run_cli, 'c', '12')

    a, b, c = json.loads(run_cli('runs', '--baseline', 'runs/a', '--format', 'json').stdout)

    # b scored another byte budget, c ran other block code
    assert [(row['baseline'], row['eval_comparable'], row['code_changed']) for row in (a, b, c)] == [
        (True, True, []), (False, False, []), (False, True, ['tmt0'])
    ]
    assert (a['vs_base'], b['vs_base']) == (0, None)
    assert c['vs_base'] == pytest.approx(c['eval_bpb'] - a['eval_bpb']) and c['vs_base'] != 0
    assert [row['dev_comparable'] for row in (a, b, c)] == [None] * 3

    # against the run with other code, the others are the ones that changed
    against = json.loads(run_cli('runs', '--baseline', 'runs/c', '--format', 'json').stdout)
    assert [row['code_changed'] for row in against] == [['tmt0'], ['tmt0'], []]

    plain = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert [(row['baseline'], row['vs_base']) for row in plain] == [(False, None)] * 3

def test_runs_ranks_and_marks_scores_on_other_data_apart(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, stub_scores: helpers.StubScores
):
    base_workspace.write('other.bin', b'mnop')

    for name, data, score in (('a', 'eval.bin', 5.0), ('b', 'other.bin', 1.0)):
        stub_scores(itertools.repeat(score))
        start_run(run_cli, name, '11', '--eval-data', data)

    def listed(*args: str) -> list[tuple[str, ...]]:
        result = run_cli('runs', *args, '--format', 'markdown')
        assert result.zero(), result.stderr

        header, _, *rows = [[cell.strip() for cell in line.split('|')] for line in result.stdout.splitlines() if line.startswith('|')]
        columns = [header.index(name) for name in ('run', 'eval bpb', 'best', 'dev bpb') if name in header]
        return [tuple(row[column] for column in columns) for row in rows]

    # one run on each, so which data the rest are held to is a tie, which the order of the rows must not decide
    expected = [('runs/a', '5.0000', '5.0000'), ('runs/b', '1.0000 *', '1.0000 *')]
    for flags in ((), ('--sort', 'bpb'), ('--sort', 'best'), ('--sort', 'bpb', '--by-seed')):
        assert listed(*flags) == expected, flags

    assert listed('--sort', 'bpb', '--baseline', 'runs/b') == [('runs/b', '1.0000', '1.0000'), ('runs/a', '5.0000 *', '5.0000 *')]

    for output, data, score in (('out', 'dev.bin', 5.0), ('z', 'other.bin', 1.0)):
        stub_scores(itertools.repeat(score))
        start_sweep(run_cli, output, '--dev-data', data)

    rows = listed('out', 'z', '--sort', 'dev')
    assert [(row[0].split('/')[0], row[-1]) for row in rows] == [('out', '5.0000')] * 2 + [('z', '1.0000 *')] * 2

def test_runs_reports_and_ranks_by_the_right_scores(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, stub_scores: helpers.StubScores
):
    stub_scores([2.0, math.nan, 3.0, 4.0, math.nan, 5.0, 6.0, 7.0])

    # each run scores twice, and the last one then loses its scores
    for name, speed in zip('abcd', (1, 3, 2, 4)):
        start_run(run_cli, name, '11', '--intervals', '9', '9', '1', '9')
        change_log(base_workspace, f'runs/{name}/manifest/model/loss.jsonl', 'updates_per_sec', speed)
    base_workspace.unlink('runs/d/manifest/model/eval.jsonl')

    def listed(*args: str) -> list[tuple[str, float | None, float | None]]:
        result = run_cli('runs', '--format', 'json', *args)
        assert result.zero(), result.stderr
        return [(row['run'], row['eval_bpb'], row['best_bpb']) for row in json.loads(result.stdout)]

    # a diverged score is no number, so it is neither zero nor the best
    assert listed('--sort', 'bpb') == [('runs/b', 4.0, 3.0), ('runs/c', 5.0, 5.0), ('runs/a', None, 2.0), ('runs/d', None, None)]
    assert [name for name, *_ in listed('--sort', 'speed')] == ['runs/d', 'runs/b', 'runs/c', 'runs/a']
    assert ('runs/d', None, None) in listed('--by-seed')

def test_runs_best_only_over_the_latest_eval_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, stub_scores: helpers.StubScores
):
    stub_scores([5.0, 1.0, 4.0])
    base_workspace.write('easy.bin', b'aaaa')

    start_run(run_cli, 'r', '11', '--steps', '1')

    for data in ('easy.bin', 'eval.bin'):
        result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1', '--eval-data', data)
        assert result.zero(), result.stderr

    row, = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert row['best_bpb'] == 4.0

def test_runs_hides_the_dev_score_of_a_candidate_trained_further(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    assert run_cli(*SWEEP).zero()
    result = run_cli('train', 'resume', 'out/model_0001/model_0001.safetensors', '7', '--steps', '1')
    assert result.zero(), result.stderr

    rows = json.loads(run_cli('runs', '--format', 'json').stdout)
    assert [(row['step'], row['dev_bpb'] is None) for row in rows] == [(2, True), (1, False)]

def test_runs_and_inspect_point_from_a_kept_best_to_its_run(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    start_run(run_cli, 'r', '11', '--keep-best', '--intervals', '1', '1', '1', '9')
    main, best = 'runs/r/model.safetensors', 'runs/r/model.best.safetensors'
    record = json.loads(base_workspace.read('runs/r/manifest/model/best.json'))

    def inspected() -> dict:
        result = run_cli('train', 'inspect', best)
        assert result.zero(), result.stderr
        summary = json.loads(result.stdout)
        assert summary['run'] is None
        return summary['kept_best_of']

    result = run_cli('runs', best)
    assert result.zero() and result.stdout == '', result.stderr
    note = f'{best} is the best checkpoint kept by {main}: eval bpb {record['bpb']:.4f} at opt step {record['opt_step']}'
    assert note in result.stderr and 'No runs found' not in result.stderr
    assert inspected() == {'checkpoint': main, 'bpb': record['bpb'], 'opt_step': record['opt_step']}
    assert run_cli('runs', '--baseline', best).error(f'kept by {main}')

    # nor with one holding a number no score can be
    change_json(base_workspace, 'runs/r/manifest/model/best.json', lambda record: record.update(bpb = 10 ** 400))
    result = run_cli('runs', best)
    assert result.zero() and 'bpb' not in result.stderr and main in result.stderr, result.stderr
    assert run_cli('train', 'resume', main, '11', '--steps', '1').fails(texts.VAL_NUMBER_BOUNDED('best.json bpb', 10 ** 400, f'<= {sys.float_info.max}'))
    assert [row['status'] for row in json.loads(run_cli('runs', '--format', 'json').stdout)] == ['complete']

    # without a record that describes the file, no score is claimed for it
    base_workspace.unlink('runs/r/manifest/model/best.json')
    result = run_cli('runs', best)
    assert result.zero() and 'bpb' not in result.stderr and main in result.stderr, result.stderr
    assert inspected() == {'checkpoint': main, 'bpb': None, 'opt_step': None}

## damaged records ##

def test_runs_json_and_damage(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    trained_runs.write('runs/a/manifest/model/manifest.json', '{')
    trained_runs.write('runs/b/manifest/model/eval.jsonl', trained_runs.read('runs/b/manifest/model/eval.jsonl') + '{"full":')

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr

    broken, whole = json.loads(result.stdout)
    assert (broken['run'], broken['status'], broken['eval_bpb']) == ('runs/a', 'unreadable', None)
    assert (whole['status'], whole['step'], whole['settings']['seed']) == ('complete', 1, 11)
    assert whole['params'] > 0 and whole['eval_bpb'] == whole['best_bpb']

    one = run_cli('runs', 'runs/b/model.safetensors', '--format', 'json')
    assert [row['status'] for row in json.loads(one.stdout)] == ['complete']

# a value in a log that the listing uses somewhere, and that raises a different error in each case
@pytest.mark.parametrize(('file', 'key', 'value'), [
    ('eval.jsonl', 'full', {'bpb': 'abc'}), ('loss.jsonl', 'updates_per_sec', 10 ** 400), ('samples.jsonl', 'path', 'a\0b')
], ids = ['type', 'overflow', 'path'])
def test_runs_marks_only_the_run_with_a_wrong_type_unreadable(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, file: str, key: str, value: object
):
    for name in ('a', 'b'): start_run(run_cli, name, '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    change_log(base_workspace, f'runs/a/manifest/model/{file}', key, value)

    for flags in (('--sort', 'step'), ('--sort', 'speed'), ('--by-seed', ), ('--curve', '--samples'), ('--baseline', 'runs/b')):
        result = run_cli('runs', *flags, '--format', 'markdown')
        assert result.zero(), (result.stderr, result.stdout)

    result = run_cli('runs', '--format', 'json', '--curve', '--samples')
    assert result.zero(), result.stderr
    assert [(row['run'], row['status']) for row in json.loads(result.stdout)] == [('runs/a', 'unreadable'), ('runs/b', 'complete')]

def test_runs_prints_samples_only_from_the_run(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    start_run(run_cli, 'a', '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    base_workspace.write('secret', 'PRIVATE')

    path = base_workspace.resolve('runs/a/manifest/model/samples') / 'x' / 'step.bin'
    path.parent.mkdir()
    path.symlink_to(base_workspace.resolve('secret'))
    change_log(base_workspace, 'runs/a/manifest/model/samples.jsonl', 'path', str(path))

    for layout in ('markdown', 'json'):
        result = run_cli('runs', '--samples', '--format', layout)
        assert result.zero(), result.stderr
        assert 'PRIVATE' not in result.stdout

@pytest.mark.parametrize(('change', 'warned'), [
    (lambda record: record['data'].pop('dev'), True),
    (lambda record: record.pop('environment'), False)
], ids = ['missing', 'no-hashes'])
def test_runs_survives_a_damaged_sweep_record(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict], object], warned: bool
):
    assert run_cli(*SWEEP).zero()
    change_json(base_workspace, 'out/sweep.json', change)

    reads = []
    original = files.read_json
    monkeypatch.setattr(files, 'read_json', lambda path: reads.append(Path(path).name) or original(path))

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr
    assert [(row['status'], row['dev_bpb']) for row in json.loads(result.stdout)] == [('complete', None)] * 2
    assert ('damaged' in result.stderr) is warned
    assert reads.count('sweep.json') == 1  # once for the sweep, not once for each candidate

def test_runs_leaves_out_a_damaged_sweep_result_alone(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    assert run_cli(*SWEEP).zero()
    first, second = map(json.loads, base_workspace.read('out/results.jsonl').splitlines())
    base_workspace.write('out/results.jsonl', json.dumps({**first, 'eval': 5}) + '\n' + json.dumps(second) + '\n')

    result = run_cli('runs', '--format', 'json')
    assert result.zero(), result.stderr
    assert [(row['status'], row['dev_bpb'] is None) for row in json.loads(result.stdout)] == [('complete', True), ('complete', False)]
    assert '1 damaged row' in result.stderr

def test_runs_leaves_out_scores_that_do_not_name_their_data(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    log = 'runs/a/manifest/model/eval.jsonl'
    rows = [json.loads(line) for line in trained_runs.read(log).splitlines()]
    trained_runs.write(log, ''.join(json.dumps({key: row[key] for key in row if key != 'data'}) + '\n' for row in rows))

    old, new = json.loads(run_cli('runs', '--format', 'json').stdout)

    assert (old['status'], old['eval_bpb'], old['best_bpb']) == ('complete', None, None)
    assert new['eval_bpb'] is not None

## tables ##

def test_runs_keeps_a_name_with_control_characters_on_its_row(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    # tmt refuses such a name, so this folder was renamed by hand
    start_run(run_cli, 'ab', '11')
    base_workspace.get('runs/ab').rename(base_workspace.get('runs/a\nb\x1b'))

    result = run_cli('runs', '--format', 'markdown', '--curve')
    _, _, row, *_ = result.stdout.splitlines()
    assert row.startswith('| runs/a\\nb\\x1b |') and row.endswith('|')
    assert '\nruns/a\\nb\\x1b\n' in result.stdout and '\x1b' not in result.stdout

def test_runs_prints_names_and_samples_as_written(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    name = '[b]a|b'  # markup to rich, and a column break to markdown
    start_run(run_cli, name, '11', '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '2')
    max(base_workspace.get(f'runs/{name}/manifest/model/samples').rglob('*.bin')).write_bytes(b'a\x1b[2J')

    result = run_cli('runs', '--samples')
    assert result.zero(), result.stderr
    assert 'a\\x1b[2J' in result.stdout and '\x1b' not in result.stdout

    assert f'runs/{name} ' in run_cli('runs').stdout
    assert '\n| runs/[b]a\\|b |' in run_cli('runs', '--format', 'markdown').stdout

## by seed ##

def test_runs_by_seed(trained_runs: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    trained_runs.write('copy.bin', trained_runs.read('train.bin', binary = True))

    start_run(run_cli, 'c', '12', '--data', 'copy.bin')  # the same training data somewhere else
    start_run(run_cli, 'd', '11')                        # run a again

    scores = {row['run']: row['eval_bpb'] for row in json.loads(run_cli('runs', '--format', 'json').stdout)}
    merged, alone = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)

    assert (merged['run'], merged['seeds'], alone['run'], alone['seeds']) == ('runs/a +2', 2, 'runs/b', 1)

    once, other = statistics.fmean((scores['runs/a'], scores['runs/d'])), scores['runs/c']
    assert merged['eval_bpb'] == pytest.approx((once + other) / 2)
    assert merged['spread']['bpb'] == pytest.approx(abs(once - other) / math.sqrt(2))
    assert 'seed' not in merged['settings'] and alone['spread'] == {}

@pytest.mark.parametrize('change', ['history', 'code', 'tokenizer', 'eval', 'status', 'no-lineage'])
def test_runs_by_seed_keeps_other_runs_apart(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    change: str
):
    for name, pair in (('a', [97, 98]), ('b', [99, 100])): base_workspace.write(f'{name}.json', json.dumps({'merges': [pair]}))
    bpe = lambda name: ('--bpe', f'{name}.json') if change == 'tokenizer' else ()
    base_workspace.write('other.bin', b'mnop')

    if change == 'history':  # both reach step 2 and end on the same data, but one began on other data
        start_run(run_cli, 'a', '11', '--data', 'other.bin', '--steps', '1')
        result = run_cli('train', 'resume', 'runs/a/model.safetensors', '11', '--steps', '1', '--data', 'train.bin')
        assert result.zero(), result.stderr

    else: start_run(run_cli, 'a', '11', *bpe('a'))

    if change == 'code': monkeypatch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))

    start_run(run_cli, 'b', '12', *bpe('b'), *(('--eval-data', 'other.bin') if change == 'eval' else ()))

    for name in ('a', 'b'):
        manifest = f'runs/{name}/manifest/model/manifest.json'
        record = json.loads(base_workspace.read(manifest))

        # a manifest of an older version cannot show that two runs are repeats
        if change == 'no-lineage': del record['training']['lineage']
        if change == 'status' and name == 'b': record['run']['status'] = 'interrupted'

        base_workspace.write(manifest, json.dumps(record))

    result = run_cli('runs', '--by-seed', '--format', 'json')
    assert result.zero(), result.stderr

    rows = [(row['run'], row['status'], row['seeds']) for row in json.loads(result.stdout)]
    assert rows == [('runs/a', 'complete', 1), ('runs/b', 'interrupted' if change == 'status' else 'complete', 1)]

def test_runs_by_seed_keeps_other_dev_data_apart(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    base_workspace.write('other.bin', b'mnop')

    for output, data in (('out', 'dev.bin'), ('other', 'other.bin')):
        start_sweep(run_cli, output, '--dev-data', data)

    rows = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert [row['seeds'] for row in rows] == [2, 2]

def test_runs_by_seed_counts_every_merged_run_towards_the_usual_code(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    with monkeypatch.context() as patch:
        patch.setitem(BLOCKS, 'tmt0', Entry(Changed, ''))
        start_run(run_cli, 'a', '11')

    for name, seed in (('b', '12'), ('c', '13')): start_run(run_cli, name, seed)

    header, _, *rows = run_cli('runs', '--by-seed', '--format', 'markdown').stdout.splitlines()
    column = [cell.strip() for cell in header.split('|')].index('code changed')

    assert {row.split('|')[1].strip(): row.split('|')[column].strip() for row in rows} == {'runs/a': 'tmt0', 'runs/b +1': '-'}

def test_runs_by_seed_ignores_the_order_a_seed_reads_files_in(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    base_workspace.write('train2.bin', b'mnop')
    for seed in ('11', '12', '13', '14'): start_run(run_cli, f's{seed}', seed, '--data', 'train*.bin')

    row, = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert row['seeds'] == 4

def test_runs_by_seed_groups_time_limited_runs_by_what_was_asked(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch
):
    def start(name: str, seed: str, step_seconds: int, *extra: str) -> str:
        # each reading of the clock moves it on, so every step measures this long
        clock = itertools.count(step = step_seconds)
        monkeypatch.setattr(runtime, 'time', SimpleNamespace(perf_counter = lambda: next(clock)))

        return start_run(run_cli, name, seed, *extra).stderr

    limited = ('--steps', '100', '--time-limit', '3')
    assert 'Training stopped at the time limit after 3 of 100 steps' in start('a', '11', 1, *limited)
    assert 'Training stopped at the time limit after 1 of 100 steps' in start('b', '12', 3, *limited)
    assert 'Training for 3 steps complete' in start('c', '13', 1, '--steps', '3', '--time-limit', '100')

    merged, other = json.loads(run_cli('runs', '--by-seed', '--format', 'json').stdout)
    assert (merged['run'], merged['seeds'], merged['step']) == ('runs/a +1', 2, 2)
    assert (other['run'], other['seeds'], other['step']) == ('runs/c', 1, 3)
