from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from typing import Any, NoReturn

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

# batch methods a block must override to support batched training (batch_end is optional)
BATCH_METHODS = (
    'batch_begin', 'batch_reset', 'batch_probe', 'batch_call', 'batch_grads', 'batch_commit', 'batch_fields'
)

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

    # batched training (optional): runtime-only streams with a leading batch axis, never saved in checkpoints.
    # A block opts in by overriding every method below except batch_end.

    @classmethod
    def batched(cls) -> bool: return all(getattr(cls, name) is not getattr(Block, name) for name in BATCH_METHODS)

    def unbatched(self) -> NoReturn: raise validation.ValidationError(f'block {type(self).__name__} does not support batched training')

    def batch_begin(self, size: int) -> None: self.unbatched()
    def batch_end(self) -> None: return None
    def batch_reset(self, rows: list[int]) -> None: self.unbatched()
    def batch_probe(self) -> mx.array: self.unbatched()
    def batch_call(self, inputs: Fields, probe: mx.array) -> FwdOutput: self.unbatched()
    def batch_grads(self, tokens: list[int], output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput: self.unbatched()
    def batch_commit(self, states: Fields, traces: Fields) -> None: self.unbatched()

    # every lazy runtime array the block holds, so each update evaluates them together with the parameters
    def batch_fields(self) -> list[mx.array]: self.unbatched()

    # optional: the dicts of arrays batch_call reads besides its arguments. A block that returns them lets the model
    # compile the batched forward and backward, so batch_call must then read nothing else that changes between steps
    def batch_inputs(self) -> list[Fields] | None: return None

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

    # batched fields carry a leading batch axis and a per-row 'weight' (0 for idle streams). Returns the weighted
    # loss and the unweighted next-token cross-entropy of every row in nats; metrics hold weighted scalar means.
    def batch_loss(self, fields: Fields, metrics: Fields) -> tuple[mx.array, mx.array]:
        raise validation.ValidationError(f'loss {type(self).__name__} does not support batched training')

    @classmethod
    def batched(cls) -> bool: return cls.batch_loss is not Loss.batch_loss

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
    # Pool rows are stored in POOL_DTYPE and updated in float32. A row is a sum of decays bounded by
    # 1 / (1 - max(sigmoid(decay))); when that bound exceeds POOL_BOUND the pool falls back to float32, since
    # float16 rounds away the + 1.0 of each hit as rows near 2048 and overflows past 65504. At the bound of
    # 64 a token repeated every step settles at most about 1.6% low.
    POOL_DTYPE = mx.float16
    POOL_BOUND = 64.0

    def batch_begin(self, size: int) -> None:
        validation.positive(size, 'batch size')
        dim = self.config['dim']

        # checked once per pass outside the update path: decay that grows mid-pass is picked up at the next pass
        retention = mx.max(mx.sigmoid(self.decay)).item()
        bound = 1.0 / (1.0 - retention) if retention < 1.0 else math.inf
        dtype = self.POOL_DTYPE if bound <= self.POOL_BOUND else mx.float32

        self._pool = TracePool(size, dtype, self.POOL_CHUNK)

        # batch_call reads only the states, kept in one dict for the whole pass so a compiled step reads their current
        # values. The pool arrays stay out of it: their shapes grow, and each new shape would compile again
        self._inputs: Fields = {'states': mx.zeros((size, dim))}
        self._batch: Fields = {
            'decaytrace': mx.zeros((size, dim)),
            'poolrows': mx.zeros((0, dim), dtype = dtype), 'poolids': mx.zeros((0, ), dtype = mx.int32), 'poolowner': mx.zeros((0, ), dtype = mx.int32)
        }

    def batch_end(self) -> None:
        for name in ('_inputs', '_batch', '_pool'):
            if hasattr(self, name): delattr(self, name)

    def batch_reset(self, rows: list[int]) -> None:
        if not rows: return
        size = self._pool.size
        validation.require(all(isinstance(row, int) and 0 <= row < size for row in rows), f'batched reset rows should be in [0, {size})')

        self._pool.reset(rows)

        # where, not a multiply, so non-finite values in a reset row cannot leak back as NaN
        mask = mx.array([row in rows for row in range(size)])[:, None]
        for fields, name in ((self._inputs, 'states'), (self._batch, 'decaytrace')): fields[name] = mx.where(mask, 0.0, fields[name])

    def batch_probe(self) -> mx.array: return mx.zeros_like(self._inputs['states'])

    def batch_call(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        return self.forward(self._inputs['states'], inputs, probe)

    def batch_grads(self, tokens: list[int], output: FwdOutput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        validation.iterable_length(tokens, range(self._pool.size), 'batched tokens')
        decay = output[2]['decay']

        hits, grow = self._pool.allocate(tokens)

        pool = [self._batch[name] for name in ('poolrows', 'poolids', 'poolowner')]
        if grow: pool = [mx.concatenate([value, mx.zeros((grow, *value.shape[1:]), dtype = value.dtype)]) for value in pool]
        rows, ids, owner = pool

        # slots freed by batch_reset are cleared this step; their count varies, so the mask is built outside pool_step
        keep = mx.ones((rows.shape[0], ), dtype = mx.bool_)
        if self._pool.freed: keep[mx.array(self._pool.freed, dtype = mx.int32)] = False

        enc_rows, rows, newids, newowner, decaytrace, decaygrad = pool_step(
            rows, ids, owner, keep, mx.array(hits, dtype = mx.int32), mx.array(tokens, dtype = mx.int32),
            decay, probegrad, self._batch['decaytrace'], self._inputs['states']
        )
        grads['decay'] = decaygrad

        return (
            grads,
            {'decaytrace': decaytrace, 'poolrows': rows, 'poolids': newids, 'poolowner': newowner},
            {'encoder_ids': ids, 'encoder_rows': enc_rows}
        )

    def batch_commit(self, states: Fields, traces: Fields) -> None:
        size, dim = self._pool.size, self.config['dim']
        self.validate_batch(size, self.statefields, states)

        validation.require(set(traces) == {'decaytrace', 'poolrows', 'poolids', 'poolowner'}, 'tmt0 batched traces do not match pool fields')
        capacity = traces['poolrows'].shape[0]
        validation.array_shape(traces['decaytrace'], (size, dim), mx.float32, 'batched block field: decaytrace')
        validation.array_shape(traces['poolrows'], (capacity, dim), self._pool.dtype, 'batched block field: poolrows')
        for name in ('poolids', 'poolowner'): validation.array_shape(traces[name], (capacity, ), mx.int32, f'batched block field: {name}')

        self._pool.commit(capacity)
        for name, value in states.items(): self._inputs[name] = mx.stop_gradient(value)
        for name, value in traces.items(): self._batch[name] = mx.stop_gradient(value)

    def batch_fields(self) -> list[mx.array]: return [*self._inputs.values(), *self._batch.values()]

    def batch_inputs(self) -> list[Fields]: return [self._inputs]

class TracePool:
    """Python-side slot bookkeeping for the batched tmt0 pool; the pool arrays themselves live in the block."""

    def __init__(self, size: int, dtype: mx.Dtype, chunk: int) -> None:
        self.dtype, self.chunk, self.capacity = dtype, chunk, 0     # dtype: storage dtype of the pool rows, chosen once per pass

        self.slots: list[dict[int, int]] = [{} for _ in range(size)]    # per stream: token -> slot
        self.free: list[int] = []       # stack of free slots
        self.freed: list[int] = []      # slots freed since the last step, cleared by the next one
        self.pending: tuple[list[int], dict[int, tuple[int, int]], int] | None = None

    @property
    def size(self) -> int: return len(self.slots)

    def reset(self, rows: list[int]) -> None:
        for row in rows:
            self.freed += self.slots[row].values()
            self.free += self.slots[row].values()
            self.slots[row] = {}

    def allocate(self, tokens: list[int]) -> tuple[list[int], int]:
        """Pick a slot per stream without committing it. Returns the slots and how many rows the pool grows by."""
        new = [row for row, token in enumerate(tokens) if token not in self.slots[row]]
        grow = -(-max(len(new) - len(self.free), 0) // self.chunk) * self.chunk
        free = [*range(self.capacity + grow - 1, self.capacity - 1, -1), *self.free] if grow else self.free

        taken = {row: (tokens[row], free[-1 - i]) for i, row in enumerate(new)}
        self.pending = (free, taken, self.capacity + grow)
        return [taken[row][1] if row in taken else self.slots[row][token] for row, token in enumerate(tokens)], grow

    def commit(self, capacity: int) -> None:
        """Commit the pending allocation once the step that used it is validated."""
        validation.require(self.pending is not None and self.pending[2] == capacity, 'tmt0 batched pool is out of sync')
        free, taken, self.capacity = self.pending

        for row, (token, slot) in taken.items(): self.slots[row][token] = slot
        del free[len(free) - len(taken):]
        self.free, self.freed, self.pending = free, [], None

@mx.compile
def pool_step(rows, ids, owner, keep, index, tokens, decay, probegrad, decaytrace, states):
    # rows may be stored in float16; the update math runs in float32 and is stored back in the pool's dtype
    decayed = mx.where(keep[:, None], rows.astype(mx.float32) * decay, 0.0)
    hit = mx.zeros((rows.shape[0], )).at[index].add(1.0)
    updated = (decayed + hit[:, None]).astype(rows.dtype)
    trace = (decay * decaytrace) + (decay * (1.0 - decay) * states)

    # each slot index appears once per step (one slot per stream and token), so adding new - old sets the value
    newids = ids.at[index].add(tokens - ids[index])
    newowner = owner.at[index].add(mx.arange(index.shape[0], dtype = mx.int32) - owner[index])

    return probegrad[owner] * decayed, updated, newids, newowner, trace, mx.sum(probegrad * trace, axis = 0)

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

    def batch_loss(self, fields: Fields, metrics: Fields) -> tuple[mx.array, mx.array]:
        crossentropy = row_crossentropy(fields['output'], fields['target'])
        metrics['ce'] = weighted_mean(crossentropy, fields['weight'])
        return metrics['ce'], crossentropy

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

    def batch_loss(self, fields: Fields, metrics: Fields) -> tuple[mx.array, mx.array]:
        x, output, target, target_emb, weight = fields['x'], fields['output'], fields['target'], fields['target_emb'], fields['weight']

        variance = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x, axis = -1) + 1e-4))
        latentpred = mx.mean(mx.square(x - target_emb), axis = -1)
        crossentropy = row_crossentropy(output, target)

        metrics['variance'] = weighted_mean(variance, weight)
        metrics['latentpred'] = weighted_mean(latentpred, weight)
        metrics['crossentropy'] = weighted_mean(crossentropy, weight)

        return weighted_mean(variance + latentpred + crossentropy, weight), crossentropy

# register

BLOCKS: dict[str, Any] = {
    'tmt0': TMT0Block
}

LOSSES: dict[str, Any] = {
    'ceonly': CEOnlyLoss,
    'tmt0': TMT0Loss
}