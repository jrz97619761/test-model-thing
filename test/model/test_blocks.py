from __future__ import annotations
import pytest

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import helpers.util as helpers

from tmt.model.blocks import BLOCKS, Block, TMT0Block, FieldNames, FwdOutput, BwdInput, GradTree, BwdOutput, EncoderGrad
from tmt.model.losses import LOSSES, Loss, CEOnlyLoss
from tmt.model.model import Model
from tmt.runtime.checkpoint import validate_config
from tmt.util.base.errors import TMTError
from tmt.util.base.types import Entry, Fields
from tmt.util.configs import VERSION, Config, TMT0Config

from typing import Any
from collections.abc import Callable

import dataclasses
import math
import json

# fixtures

type BlockInit = Callable[..., Model]

class MatrixCache(Block):
    @property
    def statefields(self) -> FieldNames: return ('matrix', 'cache')

    @property
    def tracefields(self) -> FieldNames: return ('history', )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        dim = config.core.dim
        self.proj = nn.Linear(dim, dim, bias = False)
        
        self.matrix = mx.zeros((dim, dim))
        self.cache = mx.zeros((2, dim))
        self.history = mx.zeros((dim, ))

        self.freezeall()

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        matrix = 0.5 * self.matrix + inputs['enc'][:, None] * inputs['enc'][None, :]
        cache = mx.stack([self.cache[1], inputs['x']])

        output = inputs['x'] + mx.tanh(
            self.proj(inputs['enc']) + matrix.mean(axis = 0) + self.cache.mean(axis = 0)
        )

        return FwdOutput(output, {'matrix': matrix, 'cache': cache}, {})

class Unfrozen(MatrixCache):
    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.unfreeze(keys = ['cache'], recurse = False)

class Duplicate(MatrixCache):
    @property
    def tracefields(self) -> FieldNames: return ('matrix', )

class NoWeights(Block):
    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        return FwdOutput(inputs['x'] + mx.tanh(inputs['enc']), {}, {})

@pytest.fixture
def block_init(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel) -> BlockInit:
    monkeypatch.setitem(BLOCKS, 'matrixcache', Entry(MatrixCache, ''))
    monkeypatch.setitem(BLOCKS, 'noweights', Entry(NoWeights, ''))

    # block is one block name, or a list for a pattern
    def create(block: str | list[str], **overrides: Any) -> Model:
        pattern = block if isinstance(block, list) else [block]
        return model_create({'modules.block': pattern, 'core.layers': 2, **overrides})

    return create

# tests

BLOCK_CONFIG = helpers.MockConfig().override({'core.vocab': 257}).config

@pytest.mark.parametrize(('blocktype', 'expected'), [
    (Block, ((), ())),
    (TMT0Block, (('states', ), ('decaytrace', 'embedids', 'embedrows'))),
    (MatrixCache, (('matrix', 'cache'), ('history', ))),
], ids = ['base', 'tmt0', 'matrixcache'])
def test_block_fields(blocktype: type[Block], expected: tuple[FieldNames, FieldNames]):
    block = blocktype(BLOCK_CONFIG)
    fields = ('statefields', 'tracefields')

    for field, original in zip(fields, expected):
        assert getattr(block, field) == original, f'{field} getter is wrong'
        replacement = ('replacement', )

        with pytest.raises(AttributeError): setattr(block, field, replacement)
        with pytest.raises(AttributeError): delattr(block, field)

        assert getattr(block, field) == original, f'{field} changed after edits'
        assert field not in block, f'{field} entered the MLX parameter dictionary'

def test_block_custom_config():
    assert Block(BLOCK_CONFIG).custom is None
    assert TMT0Block(BLOCK_CONFIG).custom == TMT0Config(spread = 4)

    with pytest.raises(TMTError, match = "block needs a config\\.custom entry of type 'tmt0'"):
        TMT0Block(dataclasses.replace(BLOCK_CONFIG, custom = ()))

@pytest.mark.parametrize('operation', ['commit', 'result', 'restore'])
def test_block_lazy_validation(operation: str):
    block = TMT0Block(BLOCK_CONFIG)
    assert block.schema is None

    states = mx.zeros((2, ))
    with pytest.raises(TMTError, match = 'non-matching array shape/dtype'):
        match operation:
            case 'commit': block.commit({'states': states}, {})
            case 'result': block.validate_output(mx.zeros((4, )), mx.zeros((4, )), {'states': states})
            case 'restore':
                block.restore({
                    'states': states,
                    'decaytrace': mx.zeros_like(block.decaytrace),
                    'embedids': mx.zeros((0, ), dtype = mx.int32), 'embedrows': mx.zeros((0, 4))
                })

    assert block.schema is not None

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache', 'noweights'])
def test_block_training(
    monkeypatch: pytest.MonkeyPatch, block_init: BlockInit, model_snapshot: helpers.SnapshotModel,
    block: str
):
    model: Model = block_init(block)
    initial: dict[str, Any] = model_snapshot(model)

    buffers = sum(getattr(layer, name).size for layer in model.blocks for name in layer.fields())
    paramcount = sum(value.size for _, value in util.tree_flatten(model.parameters()))
    assert model.count() == paramcount - buffers

    gradients = []
    update = model.optimizer.apply

    def capture(model, grads):
        gradients.append(dict(util.tree_flatten(grads)))
        update(model, grads)

    monkeypatch.setattr(model.optimizer, 'apply', capture)

    # train

    for current, target in [(65, 66), (66, 67), (67, 68)]:
        loss, (output, _) = model.train_step((current, target, False))
        assert output.shape == (257, )
        assert mx.isfinite(loss).item()

    assert model.optimizer.opt.state['step'].item() == 3
    assert model.optimizer.compiled is not None

    grads: dict[str, Any] = gradients[-1]

    if block == 'noweights': groups = ['encoder', 'decoder']
    else: groups = ['encoder', 'decoder', 'blocks']

    for group in groups:
        assert any(
            mx.any(value != 0).item() for name, value in grads.items() if name.startswith(f'{group}.')
        ), f'{group} gradients are all zero for {block}'

    for name, value in grads.items():
        assert mx.all(mx.isfinite(value)).item(), f'gradient {name!r} is not finite'

    final: dict[str, Any] = model_snapshot(model)
    assert any(
        final[name] != value
        for name, value in initial.items()
        if name.startswith('parameters.')
    )

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache', 'noweights'])
def test_block_step_reset(block_init: BlockInit, model_snapshot: helpers.SnapshotModel, block: str):
    model: Model = block_init(block)

    # train

    model.train_step((65, 66, False))
    if block == 'tmt0':
        layer = model.blocks[0]
        assert layer.embedids.tolist() == [65]
        assert mx.all(layer.embedrows[0] == 1.0).item()

    fields = {name for layer in model.blocks for name in layer.statefields}
    saved = model.snapshot()
    before: dict[str, Any] = model_snapshot(model)

    model.step(mx.array(90), frozen = True)
    model.evaluate()
    after: dict[str, Any] = model_snapshot(model)

    assert after.keys() == before.keys()

    changed = {name for name in before if after[name] != before[name]}
    assert all(name.rsplit('.', 1)[-1] in fields for name in changed), changed
    if fields: assert changed, 'frozen step did not change runtime state'

    model.restore(saved)
    assert model_snapshot(model) == before

    # reset test

    model.reset()
    (first, _, _), _ = model.step(mx.array(65), frozen = True)
    model.step(mx.array(66), frozen = True)
    model.reset()

    for index, layer in enumerate(model.blocks):
        for name in layer.fields():
            assert mx.all(getattr(layer, name) == 0).item(), (
                f'layer {index} field {name!r} did not reset'
            )

    (again, _, _), _ = model.step(mx.array(65), frozen = True)
    assert mx.array_equal(first, again).item()

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache'])
def test_block_eval_freeze(
    monkeypatch: pytest.MonkeyPatch, block_init: BlockInit, model_snapshot: helpers.SnapshotModel,
    block: str
):
    from tmt.runtime.benchmark import bpb_score

    model: Model = block_init(block)
    model.train_step((65, 66, False))
    before: dict[str, Any] = model_snapshot(model)

    score = bpb_score(model, [b'ABCD'], windows = (1, 2))
    assert score['full']['targets'] == 3
    assert model_snapshot(model) == before

    def trigger(*args, **kwargs): raise RuntimeError('injected')
    monkeypatch.setattr(mx, 'logsumexp', trigger)

    with pytest.raises(RuntimeError, match = 'injected'): bpb_score(model, [b'AB'])
    assert model_snapshot(model) == before

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache'])
def test_block_restore_state_rng(
    monkeypatch: pytest.MonkeyPatch, block_init: BlockInit, model_snapshot: helpers.SnapshotModel,
    block: str
):
    from tmt.runtime.runtime import sample

    def next_global(): return mx.random.uniform(shape = (1, )).item()

    def next_random(seed):
        mx.random.seed(seed)
        value = next_global()
        mx.random.seed(seed)
        return value

    model: Model = block_init(block, **{'modules.loss': 'ceonly'})
    model.train_step((65, 66, False))
    model.train_step((66, 67, True))
    assert model.optimizer.compiled is not None

    before: dict[str, Any] = model_snapshot(model)
    expected_next = next_random(817)

    sample_calls: list[tuple[list, dict]] = []
    original = model.sample

    def capture(*args, **kwargs):
        sample_calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(model, 'sample', capture)

    first = sample(model, 'The ', 5, 31)
    assert isinstance(first, bytes)
    assert len(first) == 5

    assert expected_next == next_global()
    assert model_snapshot(model) == before
    assert sample_calls

    for index, (args, kwargs) in enumerate(sample_calls):
        assert kwargs.get('key') is not None or len(args) >= 2, (
            f'training sample call {index} omitted its explicit MLX random key'
        )

    model.reset()
    reset = model_snapshot(model)

    assert sample(model, 'The ', 5, 31) == first
    assert model_snapshot(model) == reset

    def trigger(*args, **kwargs): raise RuntimeError('injected')
    monkeypatch.setattr(model, 'sample', trigger)

    expected_next = next_random(991)
    with pytest.raises(RuntimeError, match = 'injected'): sample(model, 'A prompt ', 4, 7)

    assert expected_next == next_global()
    assert model_snapshot(model) == reset

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache', ['tmt0', 'matrixcache']], ids = ['tmt0', 'matrixcache', 'mixed'])
def test_block_checkpoint(
    mock_workspace: helpers.MockWorkspace, block_init: BlockInit, model_snapshot: helpers.SnapshotModel,
    assert_snapshots_match: helpers.AssertSnapshots,
    block: str | list[str]
):
    from tmt.runtime.checkpoint import save, load
    from tmt.runtime.benchmark import cola_rollout

    # train

    model: Model = block_init(block)
    model.train_step((65, 66, False))
    model.train_step((66, 67, False))

    settings = model.config

    expected: dict[str, Any] = model_snapshot(model)

    # save and load

    path = mock_workspace.get('candidate.safetensors')
    save(path, model, settings, model.tokenizer.mergelist())
    _, metadata = mx.load(path, return_metadata = True)
    assert json.loads(metadata['tmt'])['version'] == VERSION == '2.0'
    loaded, resolved = load(path)

    assert resolved == settings, 'loaded settings differ from saved settings'

    assert loaded.config.core.dim == 4, 'restored model dimension differs'
    assert [type(layer) for layer in loaded.blocks] == [type(layer) for layer in model.blocks]
    assert mx.array_equal(loaded.decoder.decode.weight, model.decoder.decode.weight)

    assert int(loaded.optimizer.opt.state['step'].item()) == 2, 'optimizer step differs'

    assert model_snapshot(loaded) == expected

    # train again

    loaded.train_step((67, 68, False))
    model.train_step((67, 68, False))

    resumed = model_snapshot(model)
    assert_snapshots_match(model_snapshot(loaded), resumed)
    assert loaded.optimizer.opt.state['step'].item() == 3

    state = loaded.snapshot()
    assert cola_rollout(loaded, b'ABC').shape == (4, )
    loaded.restore(state)
    assert_snapshots_match(model_snapshot(loaded), resumed)

@pytest.mark.parametrize(('pattern', 'layers', 'expected'), [
    (['tmt0', 'matrixcache'], 4, [TMT0Block, MatrixCache, TMT0Block, MatrixCache]),
    (['matrixcache', 'noweights', 'tmt0'], 3, [MatrixCache, NoWeights, TMT0Block]),
], ids = ['alternate', 'three'])
def test_block_pattern(
    block_init: BlockInit, model_snapshot: helpers.SnapshotModel,
    pattern: list[str], layers: int, expected: list[type[Block]]
):
    model: Model = block_init(pattern, **{'core.layers': layers})

    assert [type(layer) for layer in model.blocks] == expected

    initial: dict[str, Any] = model_snapshot(model)
    loss, _ = model.train_step((65, 66, False))

    assert mx.isfinite(loss).item()
    assert model.optimizer.opt.state['step'].item() == 1
    assert model_snapshot(model) != initial

class CustomLoss(CEOnlyLoss):
    customtype = TMT0Config

def test_loss_custom_config(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel):
    monkeypatch.setitem(LOSSES, 'customloss', Entry(CustomLoss, ''))

    assert Loss(BLOCK_CONFIG).custom is None
    assert model_create({'modules.loss': 'customloss'}).loss.custom == TMT0Config(spread = 4)

@pytest.mark.parametrize('check', [Model, validate_config], ids = ['model', 'checkpoint'])
@pytest.mark.parametrize(('block', 'loss', 'message'), [
    (['noweights'], 'customloss', "loss 'customloss' needs a config\\.custom entry of type 'tmt0'"),
    (['noweights', 'tmt0'], 'ceonly', "block 'tmt0' needs a config\\.custom entry of type 'tmt0'"),
], ids = ['loss', 'second-block'])
def test_custom_config_missing(
    monkeypatch: pytest.MonkeyPatch,
    check: Callable[[Config], Any], block: list[str], loss: str, message: str
):
    monkeypatch.setitem(BLOCKS, 'noweights', Entry(NoWeights, ''))
    monkeypatch.setitem(LOSSES, 'customloss', Entry(CustomLoss, ''))

    # noweights reads no custom entry, so only a later block or the loss can fail
    config = helpers.MockConfig().override({'modules.block': block, 'modules.loss': loss, 'core.layers': 2}).config
    with pytest.raises(TMTError, match = message): check(dataclasses.replace(config, custom = ()))

@pytest.mark.parametrize(('blocktype', 'message'), [
    (Unfrozen, 'Frozen block field name'),
    (Duplicate, 'Unique block fields')
], ids = ['unfrozen', 'duplicate'])
def test_block_invalid_def(
    monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel,
    blocktype: type[Block], message: str
):
    monkeypatch.setitem(BLOCKS, 'invalid', Entry(blocktype, ''))

    with pytest.raises(TMTError, match = message):
        model_create({'modules.block': ['invalid']})

@pytest.mark.parametrize(
    'fault', ['missing', 'shape', 'dtype', 'output'],
    ids = ['missing-state', 'wrong-state-shape', 'wrong-state-dtype', 'wrong-output-shape']
)
def test_block_invalid_fwd(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel, fault: str):
    class Invalid(MatrixCache):
        def __call__(self, inputs: Fields, probe: mx.array):
            output, state, saved = super().__call__(inputs, probe)

            match fault:
                case 'missing': state.pop('cache')
                case 'shape': state['matrix'] = inputs['enc']
                case 'dtype': state['cache'] = state['cache'].astype(mx.float16)
                case 'output': output = output[None, :]

            return FwdOutput(output, state, saved)

    monkeypatch.setitem(BLOCKS, 'invalid', Entry(Invalid, ''))
    model: Model = model_create({'modules.block': ['invalid']})

    with pytest.raises(TMTError, match = 'Block'): model.step(mx.array(65), frozen = True)

@pytest.mark.parametrize(('fault', 'message'), [
    ('missing', 'adjusted gradient'),
    ('shape', 'adjusted gradient'),
    ('dtype', 'adjusted gradient'),
    ('nonarray', 'Expected type'),
    ('encoder', 'Sparse encoder gradient rows'),
    ('encoder-type', 'Expected type'),
    ('trace', 'history')
], ids = [
    'missing-gradient', 'gradient-shape', 'gradient-dtype',
    'non-array-gradient', 'encoder-gradient', 'encoder-type', 'trace-shape'
])
def test_block_invalid_bwd(
    monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall, model_create: helpers.CreateModel,
    fault: str, message: str
):
    class Invalid(MatrixCache):
        def grads(self, inputs: BwdInput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
            enc, traces = None, {}

            match fault:
                case 'missing': grads['proj'].pop('weight')
                case 'shape': grads['proj']['weight'] = mx.zeros((1,))
                case 'dtype': grads['proj']['weight'] = grads['proj']['weight'].astype(mx.float16)
                case 'nonarray': grads['proj']['weight'] = None
                case 'encoder': enc = EncoderGrad(mx.zeros((1, ), dtype = mx.int32), mx.zeros((1, )))
                case 'encoder-type': enc = (mx.zeros((0, ), dtype = mx.int32), mx.zeros((0, 4)))
                case 'trace': traces = {'history': mx.zeros((2, ))}

            return BwdOutput(grads, traces, enc)

    monkeypatch.setitem(BLOCKS, 'invalid', Entry(Invalid, ''))
    model: Model = model_create({'modules.block': ['invalid'], 'core.layers': 2})
    
    monkeypatch.setattr(model.optimizer, 'apply', forbid_call)
    with pytest.raises(TMTError, match = message): model.train_step((65, 66, False))

def test_block_errors_name_the_block(
    monkeypatch: pytest.MonkeyPatch, block_init: BlockInit
):
    class Narrow(Block):
        def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
            return FwdOutput(inputs['x'][:2], {}, {})

    class Mismatched(Block):
        def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
            return FwdOutput(inputs['x'] + mx.zeros((3, )), {}, {})

    monkeypatch.setitem(BLOCKS, 'narrow', Entry(Narrow, ''))
    monkeypatch.setitem(BLOCKS, 'mismatched', Entry(Mismatched, ''))

    with pytest.raises(TMTError, match = "Block 'narrow' \\(layer 1\\): "):
        block_init(['noweights', 'narrow']).step(mx.array(65))

    with pytest.raises(ValueError) as error: block_init(['noweights', 'mismatched']).step(mx.array(65))
    assert error.value.__notes__ == ["in block 'mismatched' (layer 1)"]

def test_block_feature_shape(monkeypatch: pytest.MonkeyPatch, block_init: BlockInit):
    from tmt.runtime.benchmark import cola_rollout

    model: Model = block_init('matrixcache')
    monkeypatch.setattr(model.blocks[-1], 'features', lambda _: mx.zeros((4, 4)))

    with pytest.raises(TMTError, match = 'CoLA features shape'): cola_rollout(model, b'ABC')

def test_block_init_step_pure(block_init: BlockInit, model_snapshot: helpers.SnapshotModel):
    def shared(model: Model):
        return {
            name: value
            for name, value in model_snapshot(model).items()
            if name.startswith(('parameters.encoder.', 'parameters.decoder.'))
        }

    reference: Model = block_init('tmt0')
    candidate: Model = block_init('matrixcache')

    assert shared(reference)
    assert shared(candidate) == shared(reference)

    before: dict[str, Any] = model_snapshot(candidate)
    candidate.step(mx.array(65))

    assert model_snapshot(candidate) == before

# compact tmt0 trace

class DenseTMT0Block(Block):
    customtype = TMT0Config

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        dim, self.vocab = config.core.dim, config.core.vocab

        # decay
        halflives = mx.exp(mx.linspace(0.0, math.log(float(self.custom.spread)), dim))
        retention = mx.exp(-math.log(2.0) / halflives)
        self.decay = mx.log(retention) - mx.log1p(-retention)

        # states and traces
        self.states = mx.zeros((dim,))
        self.decaytrace = mx.zeros((dim,))
        self.embedtrace = mx.zeros((self.vocab, dim))

        self.freezeall()

        # modules
        self.norm = nn.LayerNorm(dim)
        self.weights = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()
    
    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', 'embedtrace')

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * self.states) + inputs['enc'] + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state)))

        return FwdOutput(pred, {'states': state}, {'decay': decay})

    def grads(self, inputs: BwdInput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        decay = inputs.saved['decay']

        c_range = (mx.arange(self.vocab) == inputs.token)[:, None].astype(mx.float32)
        decay_embedtrace = self.embedtrace * decay

        embedtrace = decay_embedtrace + c_range
        decaytrace = (decay * self.decaytrace) + (decay * (1.0 - decay) * self.states)

        grads['decay'] = probegrad * decaytrace
        return BwdOutput(grads, {'decaytrace': decaytrace, 'embedtrace': embedtrace}, EncoderGrad(mx.arange(self.vocab, dtype = mx.int32), probegrad * decay_embedtrace))

def test_tmt0_compact_matches_dense(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel):
    monkeypatch.setitem(BLOCKS, 'tmt0dense', Entry(DenseTMT0Block, ''))

    compact: Model = model_create({'modules.block': ['tmt0'], 'core.layers': 2})
    dense: Model = model_create({'modules.block': ['tmt0dense'], 'core.layers': 2})

    def check():
        for tree in (lambda m: m.trainable_parameters(), lambda m: m.optimizer.opt.state):
            left, right = dict(util.tree_flatten(tree(compact))), dict(util.tree_flatten(tree(dense)))
            assert left.keys() == right.keys()
            for name in left: assert mx.array_equal(left[name], right[name]).item(), name

        for index, (c, d) in enumerate(zip(compact.blocks, dense.blocks)):
            for name in ('states', 'decaytrace'):
                assert mx.array_equal(getattr(c, name), getattr(d, name)).item(), f'layer {index} {name}'
            assert mx.array_equal(c.dense_embedtrace(), d.embedtrace).item(), f'layer {index} embedtrace'

    check()

    for sequence in ([65, 66, 65, 67, 68, 65, 66], [70, 70, 71]):
        compact.reset()
        dense.reset()

        for index, (current, target) in enumerate(zip(sequence, sequence[1:])):
            end = index == len(sequence) - 2
            compact.train_step((current, target, end), {})
            dense.train_step((current, target, end), {})
            check()

    assert compact.blocks[0].embedids.tolist() == [70]
    assert int(compact.optimizer.opt.state['step'].item()) == 8

def bptt_last_loss(model: Model, sequence: list[int]):
    # Full backprop through time through the model's own forward pass (Model.step). Each block's
    # state is carried to the next step as is, without the stop_gradient that Block.commit applies,
    # so mx.grad differentiates the last step's loss through the whole history.
    saved = [block.snapshot() for block in model.blocks]

    def last_loss(params):
        model.update(params)
        for block in model.blocks: block.states = mx.zeros_like(block.states)
        for byte in sequence[:-1]:
            (x, states, _), (output, _) = model.step(mx.array(byte))
            for block, state in zip(model.blocks, states): block.states = state['states']
        target = mx.array(sequence[-1])
        fields = {'x': x, 'output': output, 'target': target, 'target_emb': mx.stop_gradient(model.encoder(target))}
        return model.loss.loss(fields, {})

    params = model.trainable_parameters()
    grads = mx.grad(last_loss)(params)
    model.update(params)
    for block, fields in zip(model.blocks, saved): block.restore(fields)
    return dict(util.tree_flatten(grads))

@pytest.mark.parametrize('layers', [1, 3], ids = ['one', 'three'])
def test_tmt0_traces_match_bptt(monkeypatch: pytest.MonkeyPatch, model_create: helpers.CreateModel, layers: int):
    # With learning frozen (rate 0), the trace gradient TMT0 hands the optimizer must equal the
    # full-history BPTT gradient of the same loss. Run on CPU: this checks the maths, not a backend.
    with mx.stream(mx.cpu):
        model: Model = model_create({
            'modules.block': ['tmt0'], 'modules.loss': 'tmt0', 'core.layers': layers,
            'hparams.opt.lower': 1, 'hparams.opt.upper': 2, 'hparams.opt.rate': 0.0
        })
        model.reset()

        captured = {}
        monkeypatch.setattr(model.optimizer, 'apply', lambda _, grads: captured.update(grads = grads))

        sequence = list(b'abcabd abcabd xyz abc')
        for current, target in zip(sequence[:-1], sequence[1:]):
            model.train_step((current, target, False))

        expected = bptt_last_loss(model, sequence)
        for name, actual in util.tree_flatten(captured['grads']):
            assert mx.allclose(actual, expected[name], rtol = 1e-4, atol = 1e-6).item(), name
