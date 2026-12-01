from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from typing import Any

import tmt.util.validation as validation

# types

type GradValue = mx.array | dict[str, GradValue] | list[GradValue]
type GradTree = dict[str, GradValue]

type FieldNames = tuple[str, ...]
type Fields = dict[str, mx.array | None]

type FwdOutput = tuple[mx.array, Fields, Fields]
type BwdOutput = tuple[GradTree, Fields, Fields]

type ConfigValue = int | float | bool | tuple[ConfigValue, ...]
type Config = dict[str, ConfigValue]

type BlockSchema = dict[str, tuple[tuple[int | None, ...], mx.Dtype]]

# base classes

class Block(nn.Module):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__()
        self.config = config
        self.aux = aux
        self.schema = None

    # implementable

    @property
    def statefields(self) -> FieldNames: return ()

    @property
    def tracefields(self) -> FieldNames: return ()

    @property
    def dynamicfields(self) -> FieldNames: return ()

    def probe(self) -> mx.array: return mx.array(0.0)

    def features(self, x: mx.array) -> mx.array: return x

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput: return inputs['x'], {}, {}

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return grads, {}, {}

    def validate_runtime(self, fields: Fields) -> None: return None

    # batched training (optional): runtime-only streams with a leading batch axis, never saved in checkpoints

    def batch_begin(self, size: int) -> None:
        validation.require(False, f'block {type(self).__name__} does not support batched training')

    def batch_end(self) -> None: return None

    def batch_reset(self, rows: list[int]) -> None: return None

    def batch_probe(self) -> mx.array: return mx.array(0.0)

    def batch_call(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        validation.require(False, f'block {type(self).__name__} does not support batched training')

    def batch_grads(self, tokens: list[int], output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        validation.require(False, f'block {type(self).__name__} does not support batched training')

    def batch_commit(self, states: Fields, traces: Fields) -> None: return None

    def batch_fields(self) -> list[mx.array]: return []

    def validate_batch(self, size: int, names: FieldNames, fields: Fields) -> None:
        validation.require(set(names) == set(fields), f'batched block field names do not match block fields. names: {set(names)}, fields: {set(fields)}')
        if self.schema is None: self.create_schema()

        for name, value in fields.items():
            shape, dtype = self.schema[name]
            validation.array_shape(value, (size, *shape), dtype, f'batched block field: {name}')

    # field handling

    def fields(self) -> FieldNames: return self.statefields + self.tracefields

    def freezeall(self) -> None:
        self.freeze(keys = list(self.fields()), recurse = False)

    def reset(self) -> None:
        if self.schema is None: self.create_schema()

        for field in self.fields():
            shape, dtype = self.schema[field]
            if field in self.dynamicfields: setattr(self, field, mx.zeros((0, *shape[1:]), dtype = dtype))
            else: setattr(self, field, mx.zeros_like(getattr(self, field)))

    def snapshot(self) -> Fields:
        saved: Fields = {field: mx.array(getattr(self, field)) for field in self.fields()}
        mx.eval(*saved.values())

        return saved

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        
        for field, data in fields.items(): setattr(self, field, data)
        self.evaluate()

    def commit(self, states: Fields, traces: Fields) -> None:
        self.validate(self.statefields, states)
        self.validate(self.tracefields, traces, strict = False)

        for field, data in {**states, **traces}.items(): setattr(self, field, mx.stop_gradient(data))

    def evaluate(self) -> None:
        mx.eval(*(getattr(self, field) for field in self.fields()))

    # validation

    def create_schema(self) -> BlockSchema:
        validation.instance(self.statefields, tuple, 'block state fields')
        validation.instance(self.tracefields, tuple, 'block trace fields')

        for name in self.fields():
            validation.instance(name, str, 'block field name')
            validation.require(not name.startswith('_'), f'block field \'{name!r}\' should be public')

        validation.require(len(set(self.fields())) == len(self.fields()), 'duplicate block fields should not exist')

        validation.instance(self.dynamicfields, tuple, 'block dynamic fields')
        validation.require(set(self.dynamicfields) <= set(self.tracefields), 'dynamic fields must be trace fields')

        self.schema = {}
        trainable = dict(util.tree_flatten(self.trainable_parameters()))

        for name in self.fields():
            value = getattr(self, name, None)

            validation.instance(value, mx.array, f'block field \'{name!r}\'')
            validation.require(name not in trainable, f'block field \'{name!r}\' must be frozen')

            shape = value.shape
            if name in self.dynamicfields:
                validation.require(len(shape) >= 1, f'dynamic block field \'{name!r}\' needs at least one axis')
                shape = (None, *shape[1:])
            self.schema[name] = (shape, value.dtype)

        return self.schema

    def validate(self, names: FieldNames, fields: Fields, strict: bool = True):
        if not strict and not fields: return

        validation.require(set(names) == set(fields), f'block field names do not match block fields. names: {set(names)}, fields: {set(fields)}')
        if self.schema is None: self.create_schema()

        for name, value in fields.items():
            shape, dtype = self.schema[name]
            validation.array_shape(value, shape, dtype, f'block field: {name}')

    def validate_output(self, x: mx.array, enc: mx.array, states: Fields):
        validation.array_match(x, enc, 'model block output x')
        self.validate(self.statefields, states)

class Loss:
    nll: str | None = None  # name of the metric that holds next-token cross-entropy in nats, or None

    def __init__(self, config: Config, aux: Config) -> None:
        self.config = config
        self.aux = aux

    def loss(self, fields: Fields, metrics: Fields) -> mx.array: return mx.array(0.0)

    # batched fields carry a leading batch axis and a per-row 'weight' (0 for idle streams)
    def batch_loss(self, fields: Fields, metrics: Fields) -> mx.array:
        validation.require(False, f'loss {type(self).__name__} does not support batched training')

# implementations

class TMT0Block(Block):
    def __init__(self, config: Config, aux: Config) -> None:
        super().__init__(config, aux)

        # decay
        halflives = mx.exp(mx.linspace(0.0, math.log(float(config['spread'])), config['dim']))
        retention = mx.exp(-math.log(2.0) / halflives)
        self.decay = mx.log(retention) - mx.log1p(-retention)

        # states and traces
        self.states = mx.zeros((config['dim'],))
        self.decaytrace = mx.zeros((config['dim'],))
        self.embedids = mx.zeros((0,), dtype = mx.int32)
        self.embedrows = mx.zeros((0, config['dim']))

        self._slots: dict[int, int] = {}
        self._pending: int | None = None

        self.freezeall()

        # modules
        self.norm = nn.LayerNorm(config['dim'])
        self.weights = nn.Linear(config['dim'], config['dim'], bias = False)
        self.silu = nn.SiLU()
    
    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', 'embedids', 'embedrows')

    @property
    def dynamicfields(self) -> FieldNames: return ('embedids', 'embedrows')

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states

    def forward(self, previous: mx.array, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * previous) + inputs['enc'] + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state)))

        return pred, {'states': state}, {'decay': decay}

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput: return self.forward(self.states, inputs, probe)

    def grads(self, output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        token = int(output[0].item())   # output[0] is the input token array built from a Python int: no GPU wait
        decay = output[2]['decay']

        decayed = self.embedrows * decay
        enc_rows = probegrad * decayed

        slot = self._slots.get(token)
        if slot is None:
            ids = mx.concatenate([self.embedids, mx.array([token], dtype = mx.int32)])
            rows = mx.concatenate([decayed, mx.ones((1, decayed.shape[1]), dtype = decayed.dtype)])
        else:
            ids = self.embedids
            rows = decayed.at[slot].add(1.0)

        decaytrace = (decay * self.decaytrace) + (decay * (1.0 - decay) * self.states)
        grads['decay'] = probegrad * decaytrace

        self._pending = token
        return (
            grads,
            {'decaytrace': decaytrace, 'embedids': ids, 'embedrows': rows},
            {'encoder_ids': self.embedids, 'encoder_rows': enc_rows}
        )

    def commit(self, states: Fields, traces: Fields) -> None:
        super().commit(states, traces)

        if traces:
            token, self._pending = self._pending, None
            if token is not None and token not in self._slots: self._slots[token] = len(self._slots)

            validation.require(
                len(self._slots) == self.embedids.shape[0] == self.embedrows.shape[0],
                'tmt0 embedding trace rows and token slots are out of sync'
            )

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None

    def validate_runtime(self, fields: Fields) -> None:
        ids, rows = fields['embedids'], fields['embedrows']
        validation.require(ids.shape[0] == rows.shape[0], 'tmt0 embedding trace ids and rows differ in length')

        values = ids.tolist()
        validation.require(len(set(values)) == len(values), 'tmt0 embedding trace ids are not unique')
        validation.require(all(0 <= value < self.aux['vocab'] for value in values), 'tmt0 embedding trace id outside vocabulary')

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)

        super().restore(fields)

        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None

    def dense_embedtrace(self) -> mx.array:
        return mx.zeros((self.aux['vocab'], self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

    # batched training: each stream keeps its own state and decay trace. Embedding-trace rows live in one pool
    # shared by all streams, one row per (stream, token) pair; a stream that starts a new document frees its rows.
    # Work scales with the rows in use rather than streams x longest document.

    POOL_CHUNK = 256
    POOL_DTYPE = mx.float16     # pool rows are bounded sums of decays; their update math runs in float32

    def batch_begin(self, size: int) -> None:
        validation.positive(size, 'batch size')
        dim = self.config['dim']

        self._batch: Fields = {
            'states': mx.zeros((size, dim)), 'decaytrace': mx.zeros((size, dim)),
            'poolrows': mx.zeros((0, dim), dtype = self.POOL_DTYPE), 'poolids': mx.zeros((0, ), dtype = mx.int32), 'poolowner': mx.zeros((0, ), dtype = mx.int32)
        }
        self._bslots: list[dict[int, int]] = [{} for _ in range(size)]
        self._bfree: list[int] = []
        self._bfreed: list[int] = []
        self._bpending: list[tuple[int, int]] | None = None

    def batch_end(self) -> None:
        for name in ('_batch', '_bslots', '_bfree', '_bfreed', '_bpending'):
            if hasattr(self, name): delattr(self, name)

    def batch_reset(self, rows: list[int]) -> None:
        if not rows: return

        keep = mx.ones((len(self._bslots), )).at[mx.array(rows, dtype = mx.int32)].add(-1.0)
        for name in ('states', 'decaytrace'): self._batch[name] = self._batch[name] * keep[:, None]

        for row in rows:
            freed = sorted(self._bslots[row].values(), reverse = True)
            self._bfreed.extend(freed)
            self._bfree.extend(freed)
            self._bslots[row] = {}

    def batch_probe(self) -> mx.array: return mx.zeros_like(self._batch['states'])

    def batch_call(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        return self.forward(self._batch['states'], inputs, probe)

    def grow_pool(self, needed: int) -> None:
        rows = self._batch['poolrows']
        size = rows.shape[0]
        grow = max(needed - len(self._bfree), 0)
        grow = -(-grow // self.POOL_CHUNK) * self.POOL_CHUNK

        self._batch['poolrows'] = mx.concatenate([rows, mx.zeros((grow, rows.shape[1]), dtype = rows.dtype)])
        self._batch['poolids'] = mx.concatenate([self._batch['poolids'], mx.zeros((grow, ), dtype = mx.int32)])
        self._batch['poolowner'] = mx.concatenate([self._batch['poolowner'], mx.zeros((grow, ), dtype = mx.int32)])
        self._bfree = list(range(size + grow - 1, size - 1, -1)) + self._bfree

    def batch_grads(self, tokens: list[int], output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        validation.iterable_length(tokens, self._bslots, 'batched tokens')
        decay = output[2]['decay']

        new = sum(token not in slots for token, slots in zip(tokens, self._bslots))
        if new > len(self._bfree): self.grow_pool(new)

        free = iter(reversed(self._bfree))
        hits = [slots[token] if token in slots else next(free) for token, slots in zip(tokens, self._bslots)]

        capacity = self._batch['poolrows'].shape[0]
        index = mx.array(hits, dtype = mx.int32)
        keep = mx.ones((capacity, ))
        if self._bfreed: keep = keep.at[mx.array(self._bfreed, dtype = mx.int32)].multiply(0.0)

        ids, owner = self._batch['poolids'], self._batch['poolowner']
        enc_rows, rows, decaytrace, decaygrad = pool_step(
            self._batch['poolrows'], keep, mx.zeros((capacity, )).at[index].add(1.0), owner,
            decay, probegrad, self._batch['decaytrace'], self._batch['states']
        )
        grads['decay'] = decaygrad

        self._bpending = list(zip(tokens, hits))
        return (
            grads,
            {
                'decaytrace': decaytrace, 'poolrows': rows,
                'poolids': ids.at[index].add(mx.array(tokens, dtype = mx.int32) - ids[index]),
                'poolowner': owner.at[index].add(mx.arange(len(tokens), dtype = mx.int32) - owner[index])
            },
            {'encoder_ids': ids, 'encoder_rows': enc_rows}
        )

    def batch_commit(self, states: Fields, traces: Fields) -> None:
        size, dim = len(self._bslots), self.config['dim']
        self.validate_batch(size, self.statefields, states)

        validation.require(set(traces) == {'decaytrace', 'poolrows', 'poolids', 'poolowner'}, 'tmt0 batched traces do not match pool fields')
        capacity = traces['poolrows'].shape[0]
        validation.array_shape(traces['decaytrace'], (size, dim), mx.float32, 'batched block field: decaytrace')
        validation.array_shape(traces['poolrows'], (capacity, dim), self.POOL_DTYPE, 'batched block field: poolrows')
        for name in ('poolids', 'poolowner'): validation.array_shape(traces[name], (capacity, ), mx.int32, f'batched block field: {name}')

        hits, self._bpending = self._bpending, None
        validation.require(hits is not None, 'tmt0 batched commit needs a pending gradient step')

        for name, value in {**states, **traces}.items(): self._batch[name] = mx.stop_gradient(value)

        for row, (token, slot) in enumerate(hits):
            if token in self._bslots[row]: continue
            validation.require(self._bfree and self._bfree[-1] == slot, 'tmt0 batched pool allocation is out of sync')
            self._bfree.pop()
            self._bslots[row][token] = slot
        self._bfreed = []

    def batch_fields(self) -> list[mx.array]: return list(self._batch.values())

@mx.compile
def pool_step(rows, keep, hit, owner, decay, probegrad, decaytrace, states):
    # rows are stored in float16; the update math runs in float32 and is stored back in the pool's dtype
    stored = rows.dtype
    decayed = rows.astype(mx.float32) * (keep[:, None] * decay)
    trace = (decay * decaytrace) + (decay * (1.0 - decay) * states)
    updated = (decayed + hit[:, None]).astype(stored)

    return probegrad[owner] * decayed, updated, trace, mx.sum(probegrad * trace, axis = 0)

def weighted_mean(values: mx.array, weight: mx.array) -> mx.array:
    return mx.sum(values * weight) / mx.maximum(mx.sum(weight), 1.0)

def row_crossentropy(output: mx.array, target: mx.array) -> mx.array:
    return mx.logsumexp(output, axis = -1) - mx.take_along_axis(output, target[:, None], axis = -1)[:, 0]

class CEOnlyLoss(Loss):
    nll = 'ce'

    def __init__(self, config: Config, aux: Config): super().__init__(config, aux)

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        output, target = fields['output'], fields['target']

        if target is not None: metrics['ce'] = -output[target] + mx.logsumexp(output)
        else: metrics['ce'] = mx.array(0.0)

        return metrics['ce']

    def batch_loss(self, fields: Fields, metrics: Fields) -> mx.array:
        metrics['ce'] = weighted_mean(row_crossentropy(fields['output'], fields['target']), fields['weight'])
        return metrics['ce']

class TMT0Loss(Loss):
    nll = 'crossentropy'

    def __init__(self, config: Config, aux: Config): super().__init__(config, aux)

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb = fields['x'], fields['output'], fields['target'], fields['target_emb']

        loss = metrics['variance'] = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x) + 1e-4))
        
        metrics['latentpred'] = mx.mean(mx.square(x - target_emb))
        metrics['crossentropy'] = -output[target] + mx.logsumexp(output)

        loss = loss + metrics['latentpred']
        loss = loss - output[target] + mx.logsumexp(output) # keep this order - reyvvon

        return loss

    def batch_loss(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb, weight = fields['x'], fields['output'], fields['target'], fields['target_emb'], fields['weight']

        variance = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x, axis = -1) + 1e-4))
        latentpred = mx.mean(mx.square(x - target_emb), axis = -1)
        crossentropy = row_crossentropy(output, target)

        metrics['variance'] = weighted_mean(variance, weight)
        metrics['latentpred'] = weighted_mean(latentpred, weight)
        metrics['crossentropy'] = weighted_mean(crossentropy, weight)

        return weighted_mean(variance + latentpred + crossentropy, weight)

# register

BLOCKS: dict[str, Any] = {
    'tmt0': TMT0Block
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}