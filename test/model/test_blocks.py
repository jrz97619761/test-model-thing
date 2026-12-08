from __future__ import annotations
import pytest

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

from tmt.model.blocks import BLOCKS, Block, TMT0Block, FieldNames, Fields, FwdOutput, Config, GradTree, BwdOutput
from tmt.model.model import Model
from tmt.util.validation import ValidationError

from typing import Any

import math
import json

# fixtures

class MatrixCache(Block):
    @property
    def statefields(self) -> FieldNames: return ('matrix', 'cache')

    @property
    def tracefields(self) -> FieldNames: return ('history', )

    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.proj = nn.Linear(config['dim'], config['dim'], bias = False)
        
        self.matrix = mx.zeros((config['dim'], config['dim']))
        self.cache = mx.zeros((2, config['dim']))
        self.history = mx.zeros((config['dim'], ))

        self.freezeall()

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        matrix = 0.5 * self.matrix + inputs['enc'][:, None] * inputs['enc'][None, :]
        cache = mx.stack([self.cache[1], inputs['x']])

        output = inputs['x'] + mx.tanh(
            self.proj(inputs['enc']) + matrix.mean(axis = 0) + self.cache.mean(axis = 0)
        )

        return output, {'matrix': matrix, 'cache': cache}, {}

class Unfrozen(MatrixCache):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)
        self.unfreeze(keys = ['cache'], recurse = False)

class Duplicate(MatrixCache):
    @property
    def tracefields(self) -> FieldNames: return ('matrix', )

class NoWeights(Block):
    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        return inputs['x'] + mx.tanh(inputs['enc']), {}, {}

@pytest.fixture
def block_init(monkeypatch, model_init):
    monkeypatch.setitem(BLOCKS, 'matrixcache', MatrixCache)
    monkeypatch.setitem(BLOCKS, 'noweights', NoWeights)

    def create(block, **overrides):
        return model_init({'block': block, 'layers': 2, **overrides})

    return create

# tests

BLOCK_OVERRIDES = {'dim': 4, 'spread': 4}
AUX = {'vocab': 257}

@pytest.mark.parametrize(('blocktype', 'expected'), [
    (Block, ((), ())),
    (TMT0Block, (('states', ), ('decaytrace', 'embedids', 'embedrows'))),
    (MatrixCache, (('matrix', 'cache'), ('history', ))),
], ids = ['base', 'tmt0', 'matrixcache'])
def test_block_fields(blocktype, expected):
    block = blocktype(BLOCK_OVERRIDES, AUX)
    fields = ('statefields', 'tracefields')

    for field, original in zip(fields, expected):
        assert getattr(block, field) == original, f'{field} getter is wrong'
        replacement = ('replacement', )

        with pytest.raises(AttributeError): setattr(block, field, replacement)
        with pytest.raises(AttributeError): delattr(block, field)

        assert getattr(block, field) == original, f'{field} changed after edits'
        assert field not in block, f'{field} entered the MLX parameter dictionary'

@pytest.mark.parametrize('operation', ['commit', 'result', 'restore'])
def test_block_lazy_validation(operation):
    block = TMT0Block(BLOCK_OVERRIDES, AUX)
    assert block.schema is None

    states = mx.zeros((2, ))
    with pytest.raises(ValidationError, match = 'non-matching shape and/or dtype'):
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
def test_block_training(block, monkeypatch, block_init, model_snapshot):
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
def test_block_step_reset(block, block_init, model_snapshot):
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
def test_block_eval_freeze(block, monkeypatch, block_init, model_snapshot):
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
def test_block_restore_state_rng(block, monkeypatch, block_init, model_snapshot):
    from tmt.runtime.runtime import sample

    def next_global(): return mx.random.uniform(shape = (1, )).item()

    def next_random(seed):
        mx.random.seed(seed)
        value = next_global()
        mx.random.seed(seed)
        return value

    model: Model = block_init(block, loss = 'ceonly')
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

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache'])
def test_block_checkpoint(block, tmp_path, block_init, model_snapshot, assert_snapshots_match):
    from tmt.runtime.checkpoint import save, load
    from tmt.runtime.benchmark import cola_rollout

    # train

    model: Model = block_init(block)
    model.train_step((65, 66, False))
    model.train_step((66, 67, False))

    settings = model.config

    expected: dict[str, Any] = model_snapshot(model)

    # save and load

    path = tmp_path / 'candidate.safetensors'
    save(path, model, settings, model.tokenizer.mergelist())
    _, metadata = mx.load(path, return_metadata = True)
    assert json.loads(metadata['tmt'])['version'] == 2
    loaded, resolved = load(path)

    assert resolved == settings, 'loaded settings differ from saved settings'

    assert loaded.config['dim'] == 4, 'restored model dimension differs'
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

@pytest.mark.parametrize('block', ['tmt0', 'matrixcache'])
def test_tied_checkpoint(block, tmp_path, block_init, model_snapshot, assert_snapshots_match):
    from tmt.runtime.checkpoint import save, load

    model: Model = block_init(block, tie = True)
    model.train_step((65, 66, False))

    path = tmp_path / 'tied.safetensors'
    save(path, model, model.config, None)

    names = set(mx.load(path))
    assert {'m.encoder.embed.weight', 'm.decoder.bias', 'o.decoder.bias.m'} <= names
    assert not any('decoder.decode' in name for name in names)

    loaded, resolved = load(path)
    assert resolved['tie'] is True and loaded.decoder.tied
    assert model_snapshot(loaded) == model_snapshot(model)

    loaded.train_step((66, 67, False))
    model.train_step((66, 67, False))
    assert_snapshots_match(model_snapshot(loaded), model_snapshot(model))

@pytest.mark.parametrize(('blocktype', 'message'), [
    (Unfrozen, 'must be frozen'),
    (Duplicate, 'duplicate block field')
], ids = ['unfrozen', 'duplicate'])
def test_block_invalid_def(monkeypatch, blocktype, message, model_init):
    monkeypatch.setitem(BLOCKS, 'invalid', blocktype)

    with pytest.raises(ValidationError, match = message):
        model_init({'block': 'invalid'})

@pytest.mark.parametrize(
    'fault', ['missing', 'shape', 'dtype', 'output'],
    ids = ['missing-state', 'wrong-state-shape', 'wrong-state-dtype', 'wrong-output-shape']
)
def test_block_invalid_fwd(monkeypatch, fault, model_init):
    class Invalid(MatrixCache):
        def __call__(self, inputs: Fields, probe: mx.array):
            output, state, aux = super().__call__(inputs, probe)

            match fault:
                case 'missing': state.pop('cache')
                case 'shape': state['matrix'] = inputs['enc']
                case 'dtype': state['cache'] = state['cache'].astype(mx.float16)
                case 'output': output = output[None, :]

            return output, state, aux

    monkeypatch.setitem(BLOCKS, 'invalid', Invalid)
    model: Model = model_init({'block': 'invalid'})

    with pytest.raises(ValidationError, match = 'block'): model.step(mx.array(65), frozen = True)

@pytest.mark.parametrize(('fault', 'message'), [
    ('missing', 'adjusted gradient'),
    ('shape', 'adjusted gradient'),
    ('dtype', 'adjusted gradient'),
    ('nonarray', 'array should be of type'),
    ('encoder', 'encoder gradient'),
    ('trace', 'history')
], ids = [
    'missing-gradient', 'gradient-shape', 'gradient-dtype',
    'non-array-gradient', 'encoder-gradient', 'trace-shape'
])
def test_block_invalid_bwd(monkeypatch, fault, message, forbid_call, model_init):
    class Invalid(MatrixCache):
        def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
            enc, traces = {}, {}

            match fault:
                case 'missing': grads['proj'].pop('weight')
                case 'shape': grads['proj']['weight'] = mx.zeros((1,))
                case 'dtype': grads['proj']['weight'] = grads['proj']['weight'].astype(mx.float16)
                case 'nonarray': grads['proj']['weight'] = None
                case 'encoder': enc = {'encoder': mx.zeros((1, ))}
                case 'trace': traces = {'history': mx.zeros((2, ))}

            return grads, traces, enc

    monkeypatch.setitem(BLOCKS, 'invalid', Invalid)
    model: Model = model_init({'block': 'invalid', 'layers': 2})
    
    monkeypatch.setattr(model.optimizer, 'apply', forbid_call)
    with pytest.raises(ValidationError, match = message): model.train_step((65, 66, False))

class BeginOnly(MatrixCache):
    def batch_begin(self, size: int) -> None: return None

@pytest.mark.parametrize(('method', 'args'), [
    ('batch_reset', ([0], )),
    ('batch_probe', ()),
    ('batch_call', ({}, mx.array(0.0))),
    ('batch_grads', ([65], None, {}, mx.array(0.0))),
    ('batch_commit', ({}, {})),
    ('batch_fields', ()),
], ids = ['reset', 'probe', 'call', 'grads', 'commit', 'fields'])
def test_block_batch_defaults(method, args):
    block = BeginOnly(BLOCK_OVERRIDES, AUX)
    block.batch_begin(1)

    with pytest.raises(ValidationError, match = 'BeginOnly does not support batched training'): getattr(block, method)(*args)
    block.batch_end()

def test_block_feature_shape(monkeypatch, block_init):
    from tmt.runtime.benchmark import cola_rollout

    model: Model = block_init('matrixcache')
    monkeypatch.setattr(model.blocks[-1], 'features', lambda _: mx.zeros((4, 4)))

    with pytest.raises(ValidationError, match = 'feature'): cola_rollout(model, b'ABC')

def test_block_init_step_pure(block_init, model_snapshot):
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
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        # decay
        halflives = mx.exp(mx.linspace(0.0, math.log(float(config['spread'])), config['dim']))
        retention = mx.exp(-math.log(2.0) / halflives)
        self.decay = mx.log(retention) - mx.log1p(-retention)

        # states and traces
        self.states = mx.zeros((config['dim'],))
        self.decaytrace = mx.zeros((config['dim'],))
        self.embedtrace = mx.zeros((aux['vocab'], config['dim']))

        self.freezeall()

        # modules
        self.norm = nn.LayerNorm(config['dim'])
        self.weights = nn.Linear(config['dim'], config['dim'], bias = False)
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

        return pred, {'states': state}, {'decay': decay}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        decay = output[2]['decay']

        c_range = (mx.arange(self.aux['vocab']) == output[0])[:, None].astype(mx.float32)
        decay_embedtrace = self.embedtrace * decay

        embedtrace = decay_embedtrace + c_range
        decaytrace = (decay * self.decaytrace) + (decay * (1.0 - decay) * self.states)

        grads['decay'] = probegrad * decaytrace
        return grads, {'decaytrace': decaytrace, 'embedtrace': embedtrace}, {'encoder': probegrad * decay_embedtrace}

def test_tmt0_compact_matches_dense(monkeypatch, model_init):
    monkeypatch.setitem(BLOCKS, 'tmt0dense', DenseTMT0Block)

    compact: Model = model_init({'block': 'tmt0', 'layers': 2})
    dense: Model = model_init({'block': 'tmt0dense', 'layers': 2})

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

@pytest.mark.parametrize('tie', [False, True], ids = ['untied', 'tied'])
@pytest.mark.parametrize('layers', [1, 3], ids = ['one', 'three'])
def test_tmt0_traces_match_bptt(monkeypatch, model_init, layers, tie):
    # With learning frozen (rate 0), the trace gradient TMT0 hands the optimizer must equal the
    # full-history BPTT gradient of the same loss. Run on CPU: this checks the maths, not a backend.
    # A tied head reads the table once per step and never feeds the state, so the traces stay exact.
    with mx.stream(mx.cpu):
        model: Model = model_init({'block': 'tmt0', 'loss': 'tmt0', 'layers': layers, 'lr': (1, 2, 0.0), 'tie': tie})
        model.reset()

        captured = {}
        monkeypatch.setattr(model.optimizer, 'apply', lambda _, grads: captured.update(grads = grads))

        sequence = list(b'abcabd abcabd xyz abc')
        for current, target in zip(sequence[:-1], sequence[1:]):
            model.train_step((current, target, False))

        expected = bptt_last_loss(model, sequence)
        assert dict(util.tree_flatten(captured['grads'])).keys() == expected.keys()
        assert ('decoder.bias' in expected) == tie and ('decoder.decode.weight' in expected) != tie
        for name, actual in util.tree_flatten(captured['grads']):
            assert mx.allclose(actual, expected[name], rtol = 1e-4, atol = 1e-6).item(), name

# batched tmt0 pool

def repeated_pool(model_init, spread, steps = 600):
    model: Model = model_init({'spread': spread})
    model.batch_begin(1)
    model.batch_reset([0])
    for _ in range(steps): model.batch_train_step([65], [65], [1.0])

    return model, model.blocks[0]._batch['poolrows']

def test_tmt0_pool_dtype_follows_bound(monkeypatch, model_init, model_snapshot):
    from tmt.runtime.checkpoint import DEFAULT_CONFIG

    default: Model = model_init({'spread': DEFAULT_CONFIG['spread']})
    default.batch_begin(1)
    assert default.blocks[0]._batch['poolrows'].dtype == mx.float16

    # a long half-life puts rows for a repeated token past what float16 can count
    fallback, rows = repeated_pool(model_init, 4096)
    assert rows.dtype == mx.float32

    monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', mx.float32)
    reference, expected = repeated_pool(model_init, 4096)
    assert mx.array_equal(rows, expected).item()
    assert model_snapshot(fallback) == model_snapshot(reference)

    # forced float16 rows stop decaying and drift several percent from float32
    monkeypatch.setattr(TMT0Block, 'POOL_DTYPE', mx.float16)
    monkeypatch.setattr(TMT0Block, 'POOL_BOUND', math.inf)
    _, forced = repeated_pool(model_init, 4096)
    assert forced.dtype == mx.float16
    assert (mx.max(mx.abs(forced[0].astype(mx.float32) - expected[0]) / expected[0]) > 0.02).item()
