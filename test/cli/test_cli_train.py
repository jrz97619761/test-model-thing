from __future__ import annotations
import json
from pathlib import Path
from types import NoneType, SimpleNamespace

import pytest

import helpers.util as helpers
from helpers.cli import INTERVALS, LONG, SAMPLE, TRAIN_START, start_run

from tmt.model.blocks import BLOCKS
from tmt.util.base import texts
from tmt.util.base.types import Entry
from tmt.util.base.errors import TMTError

from tmt.runtime import runtime

## start ##

@pytest.mark.parametrize('option', ['--run', '--name'])
@pytest.mark.parametrize('name', [
    '', '.', '..', '../x', '/absolute', 'nested/name', 'nested\\name', 'a\nb', pytest.param('n' * 201, id = 'long')
])
def test_train_invalid_run_name(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    option: str, name: str
):
    before = set(base_workspace.iterdir())

    result = run_cli(*TRAIN_START, option, name)
    assert result.fails(texts.VAL_STR_FILENAME(name))

    assert set(base_workspace.iterdir()) == before

@pytest.mark.parametrize(('seed', 'options', 'message'), [
    ('-1', (), texts.VAL_NUMBER_SEED('Seed', -1)),
    (str(2**64), (), texts.VAL_NUMBER_SEED('Seed', 2**64)),
    ('11', ('--sample', 'The ', '-1', '4'), texts.VAL_NUMBER_SEED('--sample SEED', -1)),
    ('11', ('--sample', 'The ', str(2**64), '4'), texts.VAL_NUMBER_SEED('--sample SEED', 2**64)),
    ('11', ('--steps', '0'), texts.VAL_NUMBER_POSITIVE('--steps', 0, True)),
    ('11', ('--length', '0'), texts.VAL_NUMBER_POSITIVE('--length', 0, True)),
    ('11', ('--intervals', '0', '1', '1', '1'), texts.VAL_NUMBER_POSITIVE('--intervals LOG', 0, True)),
    ('11', ('--intervals', '1', '-1', '1', '1'), texts.VAL_NUMBER_POSITIVE('--intervals SAVE', -1, True)),
    ('11', ('--intervals', '1', '1', '0', '1'), texts.VAL_NUMBER_POSITIVE('--intervals EVAL', 0, True)),
    ('11', ('--intervals', '1', '1', '1', '0'), texts.VAL_NUMBER_POSITIVE('--intervals SAMPLE', 0, True)),
    ('11', ('--sample', 'The ', '11', '0'), texts.VAL_NUMBER_POSITIVE('--sample LENGTH', 0, True)),
    ('11', ('--sample', '', '11', '4'), texts.VAL_ITER_NONEMPTY('--sample PROMPT', False)),
], ids = [
    'seed-low', 'seed-high', 'sample-seed-low', 'sample-seed-high', 'steps', 'length', 'log', 'save', 'eval', 'sample',
    'sample-length', 'sample-prompt'
])
def test_train_invalid_inputs(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    seed: str, options: helpers.CLIArgs, message: str
):
    monkeypatch.setattr(runtime.model, 'Model', forbid_call)

    args = ['train', 'start', '--data', 'train.bin', '--eval-data', 'eval.bin', '--run', 'bad', *options]

    result = run_cli(*args, '--', 'model.json', seed)
    assert result.fails(message), result.stderr

    assert not base_workspace.exists(base_workspace.runs)

def test_train_start_preserves_checkpoint(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall
):
    folder = 'runs/named'
    checkpoint = f'{folder}/{base_workspace.checkpoint}'

    base_workspace.mkdir(folder)
    base_workspace.write(checkpoint, b'original checkpoint')

    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)

    result = run_cli(*TRAIN_START, '--run', 'named')
    assert result.fails(texts.VAL_PATH_NOTEXISTS(checkpoint))

    assert base_workspace.read(checkpoint, binary = True) == b'original checkpoint'
    assert list(base_workspace.iterdir(folder)) == [base_workspace.get(checkpoint)]

@pytest.mark.parametrize(('contents', 'tp'), [
    ('[]', list), ('"merges"', str), ('null', NoneType)
], ids = ['list', 'string', 'null'])
def test_train_invalid_bpe(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    contents: str, tp: type
):
    monkeypatch.setattr(runtime, 'TrainingRun', forbid_call)
    base_workspace.write('bpe.json', contents)

    result = run_cli(*TRAIN_START, '--bpe', 'bpe.json')
    assert result.fails(texts.VAL_INSTANCE('BPE tokenizer bpe.json', tp, dict))
    assert result.notraceback()
    
    assert not base_workspace.exists(base_workspace.runs)

@pytest.mark.parametrize('data', [
    ('--data', 'missing/*', '--eval-data', 'eval.bin'),
    ('--data', 'train.bin', '--eval-data', 'missing/*')
], ids = ['train', 'eval'])
def test_train_invalid_data(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    data: helpers.CLIArgs
):
    args = ['train', 'start', 'model.json', '11', '--run', 'retry', '--steps', '1']

    result = run_cli(*args, *data)
    assert result.check(helpers.CLIResult(1), stderr = result.ignore)

    assert not base_workspace.exists('runs/retry')

    result = run_cli(*args, '--data', 'train.bin', '--eval-data', 'eval.bin')
    assert result.zero(), result.stderr

    root = base_workspace.set_cwd('runs/retry')
    assert root.is_file(base_workspace.checkpoint)

    manifest = json.loads(root.read(f'manifest/model/manifest.json'))

    assert manifest['run']['status'] == 'complete'
    assert manifest['progress']['completed'] == 1

@pytest.mark.parametrize(('eval_data', 'extra', 'message'), [
    (b'efgh', ('--length', '1'), texts.VAL_NUMBER_POSITIVE("Byte documents (eval glob 'eval.bin', byte budget 1)", 0, True)),
    (b'AB', ('--length', '2', '--bpe', 'bpe.json'), texts.RUN_NO_EVAL_TARGETS('eval.bin', 2)),
], ids = ['byte', 'bpe'])
def test_train_empty_eval_targets(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    eval_data: bytes, extra: helpers.CLIArgs, message: str
):
    base_workspace.write('eval.bin', eval_data)
    base_workspace.write('bpe.json', json.dumps({'merges': [[65, 66]]}))

    monkeypatch.setattr(runtime.model.Model, 'train_step', forbid_call)

    result = run_cli(*TRAIN_START, '--run', 'short', *extra)
    assert result.fails(message), result.stderr

    assert not base_workspace.exists(base_workspace.runs)

@pytest.fixture
def training_runs(record_call_helper: helpers.RecordCallHelper) -> helpers.RecordCall:
    return record_call_helper(runtime, 'TrainingRun', SimpleNamespace(run = lambda: None, eval_bpb = None))

@pytest.mark.parametrize(('extra', 'expected'), [
    (('--run', 'named'), 'runs/named/model.safetensors'),
    (('--run', 'named', '--name', 'custom'), 'runs/named/custom.safetensors'),
    ((), 'runs/fixed/model.safetensors'),
], ids = ['run', 'name', 'stamp'])
def test_train_start_dispatch(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    monkeypatch: pytest.MonkeyPatch, training_runs: helpers.RecordCall,
    extra: helpers.CLIArgs, expected: str
):
    from tmt.util import files

    monkeypatch.setattr(files, 'stamp', lambda _: 'fixed')
    
    result = run_cli('train', 'start', 'model.json', '13', '--data', 'train.bin', '--eval-data', 'eval.bin', '--steps', '2', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = training_runs

    assert args[0] == Path(expected)
    assert args[1:3] == ('train.bin', 'eval.bin')
    assert args[3] is not None and args[4] is None
    assert args[5:] == (13, 2, INTERVALS, SAMPLE)

    assert callable(kwargs.pop('callback'))
    assert kwargs == {'resume': False, 'max_bytes': 8192, 'keep_best': False, 'time_limit': None}

def test_train_long_path_single_line(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture,
    training_runs: helpers.RecordCall
):
    result = run_cli(*TRAIN_START, '--run', LONG)
    assert result.zero(), result.stderr

    # stderr is not a terminal here, so a wrapped path would break across lines
    assert str(base_workspace.get(f'runs/{LONG}/model.safetensors').resolve()) in result.stderr

def test_train_start_overrides(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    result = run_cli(*TRAIN_START, '--steps', '1', '--run', 'r', '--set', 'core.dim=8', '--set', 'custom.tmt0.spread=2')
    assert result.zero(), result.stderr

    model = json.loads(base_workspace.read('runs/r/manifest/model/manifest.json'))['model']
    assert (model['core']['dim'], model['custom'][0]['data']['spread']) == (8, 2)

    assert run_cli(*TRAIN_START, '--run', 'q', '--set', 'core.dim=big').fails(texts.VAL_INSTANCE('config.core.dim', str, int))
    assert not base_workspace.exists('runs/q')

## resume ##

@pytest.mark.parametrize(('extra', 'data'), [
    ((), ('data/train/**', 'data/eval/**')),
    (('--data', 'train.bin'), ('train.bin', 'data/eval/**')),
    (('--eval-data', 'eval.bin'), ('data/train/**', 'eval.bin')),
], ids = ['defaults', 'train', 'eval'])
def test_train_resume_dispatch(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture, mock_data: helpers.MockData,
    training_runs: helpers.RecordCall,
    extra: helpers.CLIArgs, data: helpers.CLIArgs
):
    mock_data('train', 'eval')
    
    result = run_cli('train', 'resume', 'model.safetensors', '13', *extra)
    assert result.zero(), result.stderr

    (args, kwargs), = training_runs
    assert callable(kwargs.pop('callback'))

    assert args == (Path('model.safetensors'), *data, None, None, 13, 10000, INTERVALS, SAMPLE)
    assert kwargs == {'resume': True, 'max_bytes': 8192, 'keep_best': False, 'time_limit': None}
    assert 'No manifest for model.safetensors, using the defaults' in result.stderr

def test_train_resume_reuses_recorded_settings(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    def record() -> dict:
        return json.loads(base_workspace.read('runs/r/manifest/model/manifest.json'))

    start_run(
        run_cli, 'r', '11', '--steps', '1',
        '--length', '3', '--intervals', '7', '8', '9', '6', '--sample', 'a b', '5', '2'
    )
    first = record()

    result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1')
    assert result.zero(), result.stderr
    assert "--data train.bin --eval-data eval.bin --length 3 --intervals 7 8 9 6 --sample 'a b' 5 2" in result.stderr

    for key in ('data', 'intervals', 'sampling'): assert record()[key] == first[key]

    # a typed flag wins over the record, even when it types the default
    result = run_cli('train', 'resume', 'runs/r/model.safetensors', '11', '--steps', '1', '--length', '8192')
    assert result.zero(), result.stderr
    assert '--length' not in result.stderr
    assert record()['data']['eval']['max_bytes'] == 8192
    assert record()['intervals'] == first['intervals']

def test_train_resume_of_a_kept_best(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    main, best = 'runs/r/model.safetensors', 'runs/r/model.best.safetensors'

    def record(name: str) -> dict:
        return json.loads(base_workspace.read(f'runs/r/manifest/{name}/manifest.json'))

    def resume(path: str) -> helpers.CLIResult: return run_cli('train', 'resume', path, '11', '--steps', '1')

    start_run(
        run_cli, 'r', '11', '--steps', '1', '--keep-best',
        '--length', '3', '--intervals', '7', '8', '9', '6', '--sample', 'a b', '5', '2'
    )
    first = record('model')

    result = resume(best)
    assert result.zero(), result.stderr
    assert f'using the data and reporting settings of {main}, without --keep-best' in result.stderr
    assert f'Resuming overwrites {best}' in result.stderr

    for key in ('data', 'intervals', 'sampling'): assert record('model.best')[key] == first[key]
    assert 'keep_best' not in record('model.best')['training']
    assert not base_workspace.exists('runs/r/manifest/model/best.json')

    # the run still keeps its best, but that file has been trained on by itself since
    assert resume(main).fails(texts.RUN_KEEP_BEST(best))

    # a new best takes the name, so the manifest of the weights that were there is set aside
    base_workspace.unlink(best)
    result = resume(main)
    assert result.zero(), result.stderr
    assert base_workspace.exists('runs/r/manifest/model/best.json')
    assert not base_workspace.exists('runs/r/manifest/model.best/manifest.json')

def test_train_resume_damaged_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path, run_cli: helpers.CLIFixture,
    training_runs: helpers.RecordCall
):
    base_workspace.mkdir('manifest/model')
    base_workspace.write('manifest/model/manifest.json', '{')

    typed = (
        'train', 'resume', 'model.safetensors', '11', '--data', 'train.bin', '--eval-data', 'eval.bin', '--length', '3',
        '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '1', '--no-keep-best'
    )
    result = run_cli(*typed)
    assert result.zero(), result.stderr

    # one setting left to the record
    assert run_cli(*typed[:-1]).fails(texts.FILES_INVALID_JSON('manifest/model/manifest.json'))

    with pytest.raises(TMTError) as error: runtime.recorded_settings(checkpoint)
    assert error.value.__cause__ is None  # no traceback

def test_train_resume_keeps_the_initial_seed(base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture):
    start_run(run_cli, 'a', '11', '--keep-best')

    def seeds(*paths: str) -> list[int | None]:
        return [row['settings']['seed'] for row in json.loads(run_cli('runs', *paths, '--format', 'json').stdout)]

    for path, seed in (('runs/a/model.safetensors', '5'), ('runs/a/model.best.safetensors', '6')):
        result = run_cli('train', 'resume', path, seed, '--steps', '1')
        assert result.zero(), result.stderr

    assert seeds() == [11, 11]
    assert json.loads(run_cli('train', 'inspect', 'runs/a/model.safetensors').stdout)['run']['seed'] == 11

    # a damaged manifest that nothing is taken from does not stop a resume, but the seed is lost with it
    base_workspace.write('runs/a/manifest/model/manifest.json', '{')
    result = run_cli(
        'train', 'resume', 'runs/a/model.safetensors', '7', '--steps', '1', '--data', 'train.bin', '--eval-data', 'eval.bin',
        '--intervals', '1', '1', '1', '1', '--sample', 'a', '1', '1', '--length', '4', '--no-keep-best'
    )
    assert result.zero(), result.stderr
    assert seeds('runs/a/model.safetensors') == [None]

## list ##

@pytest.mark.parametrize('module', ['block', 'loss'])
def test_train_list(
    run_cli: helpers.CLIFixture, monkeypatch: pytest.MonkeyPatch,
    module: str
):
    from tmt.model.blocks import BLOCKS
    from tmt.model.losses import LOSSES
    from tmt.util.base.types import Entry

    registry, other = (BLOCKS, LOSSES) if module == 'block' else (LOSSES, BLOCKS)

    monkeypatch.setitem(registry, 'probe[x]', Entry(object, 'Listed [here].'))
    monkeypatch.setitem(other, 'unlisted', Entry(object, 'Other registry.'))

    result = run_cli('train', 'list', module)
    assert result.zero(), result.stderr

    assert result.stdout.splitlines() == [f'{name}: {entry.desc}' for name, entry in registry.items()]
    assert result.stdout.splitlines()[-1] == 'probe[x]: Listed [here].'

## inspect ##

def test_inspect_checkpoint_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture
):
    from tmt.runtime.checkpoint import load

    result = run_cli('train', 'inspect', str(checkpoint))
    assert result.zero(), result.stderr

    summary = json.loads(result.stdout)

    assert summary['opt_step'] == 0 and summary['param_count'] > 0
    assert summary['config'] == load(checkpoint).config.dump()
    assert summary['config']['core']['vocab'] == 257
    assert summary['run'] is None

    manifest = base_workspace.set_cwd('manifest/model')
    manifest.mkdir('')
    manifest.write('manifest.json', json.dumps({'run': {'status': 'complete'}, 'training': {'seed': 5, 'init_seed': 17}, 'progress': {'completed': 23}}))
    
    result = run_cli('train', 'inspect', str(checkpoint))
    assert result.zero(), result.stderr

    assert json.loads(result.stdout)['run'] == {'status': 'complete', 'seed': 17, 'completed': 23}

@pytest.mark.parametrize(('record', 'message'), [
    ('{', texts.FILES_INVALID_JSON('manifest/model/manifest.json')),
    ('[]', texts.VAL_INSTANCE('manifest', list, dict)),
    ('{}', texts.VAL_INSTANCE('manifest.run', NoneType, dict)),
    ('{"run": {}, "training": [], "progress": {}}', texts.VAL_INSTANCE('manifest.training', list, dict)),
], ids = ['broken', 'list', 'no-run', 'training-list'])
def test_inspect_invalid_manifest(
    base_workspace: helpers.MockWorkspace, checkpoint: Path,
    run_cli: helpers.CLIFixture,
    record: str, message: str
):
    manifest = base_workspace.set_cwd('manifest/model')
    manifest.mkdir('')
    manifest.write('manifest.json', record)

    result = run_cli('train', 'inspect', checkpoint.name)
    assert result.fails(message) and not result.stdout, result.stderr

    with helpers.fails(message) as error: runtime.inspect(checkpoint.name)
    assert 'manifest/model/manifest.json' in str(error.value)
    assert error.value.__cause__ is None  # no traceback

def test_inspect_invalid_checkpoint(
    base_workspace: helpers.MockWorkspace, run_cli: helpers.CLIFixture
):
    base_workspace.write('invalid.safetensors', b'invalid')
    
    result = run_cli('train', 'inspect', 'invalid.safetensors')
    assert result.fails(texts.VAL_EQUALITY('Checkpoint header length (truncated!)', 7, 8, False)) and not result.stdout, result.stderr
