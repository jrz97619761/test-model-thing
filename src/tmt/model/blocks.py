from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from typing import Any, ClassVar, NamedTuple

import tmt.util.validation as validation
import tmt.util.configs as configs

# types

type GradValue = mx.array | dict[str, GradValue] | list[GradValue]
type GradTree = dict[str, GradValue]

type FieldNames = tuple[str, ...]
type Fields = dict[str, mx.array | None]

class FwdOutput(NamedTuple):
    '''What a block's forward returns: its output, its new states, and any values it saves for its own grads().'''

    x: mx.array
    states: Fields
    saved: Fields

class BwdInput(NamedTuple):
    '''What grads() gets for one block: the step's input token, and the states and saved values that block's forward returned.'''

    token: mx.array
    states: Fields
    saved: Fields

class EncoderGrad(NamedTuple):
    '''Rows a block adds to the encoder's embedding gradient: rows[i] goes to token ids[i].'''

    ids: mx.array
    rows: mx.array

class BwdOutput(NamedTuple):
    grads: GradTree
    traces: Fields
    encoder: EncoderGrad | None = None

type BlockSchema = dict[str, tuple[tuple[int | None, ...], mx.Dtype]]

class Entry(NamedTuple):
    cls: Any
    desc: str

# base classes

def find_custom(cls: type[Block] | type[Loss], config: configs.Config, name: str) -> configs.CustomConfig | None:
    '''The config.custom entry a block or loss class reads, or None if it reads none.'''

    if cls.customtype is None: return None

    custom = config.find(cls.customtype)
    validation.require(custom is not None, f'{name} needs a config.custom entry of type {cls.customtype.type!r}')

    return custom

def validate(config: configs.Config) -> None:
    '''Checks what parsing cannot: the whole config, that its modules exist, and that each one's custom format is in config.custom.'''

    config.check()

    for name in config.modules.block:
        validation.key_exists(name, BLOCKS)
        find_custom(BLOCKS[name].cls, config, f'block {name!r}')

    validation.key_exists(config.modules.loss, LOSSES)
    find_custom(LOSSES[config.modules.loss].cls, config, f'loss {config.modules.loss!r}')

class Block(nn.Module):
    customtype: ClassVar[type[configs.CustomConfig] | None] = None  # the config.custom format this block reads, if any

    def __init__(self, config: configs.Config) -> None:
        super().__init__()

        self.config = config
        self.custom = find_custom(type(self), config, 'block')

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

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput: return FwdOutput(inputs['x'], {}, {})

    def grads(self, inputs: BwdInput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        return BwdOutput(grads, {})

    def validate_runtime(self, fields: Fields) -> None: return None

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
    customtype: ClassVar[type[configs.CustomConfig] | None] = None  # the config.custom format this loss reads, if any

    def __init__(self, config: configs.Config) -> None:
        self.config = config
        self.custom = find_custom(type(self), config, 'loss')

    def loss(self, fields: Fields, metrics: Fields) -> mx.array: return mx.array(0.0)

# implementations

class TMT0Block(Block):
    customtype = configs.TMT0Config

    def __init__(self, config: configs.Config) -> None:
        super().__init__(config)
        dim = config.core.dim

        # decay
        halflives = mx.exp(mx.linspace(0.0, math.log(float(self.custom.spread)), dim))
        retention = mx.exp(-math.log(2.0) / halflives)
        self.decay = mx.log(retention) - mx.log1p(-retention)

        # states and traces
        self.states = mx.zeros((dim,))
        self.decaytrace = mx.zeros((dim,))
        self.embedids = mx.zeros((0,), dtype = mx.int32)
        self.embedrows = mx.zeros((0, dim))

        self._slots: dict[int, int] = {}
        self._pending: int | None = None

        self.freezeall()

        # modules
        self.norm = nn.LayerNorm(dim)
        self.weights = nn.Linear(dim, dim, bias = False)
        self.silu = nn.SiLU()
    
    @property
    def statefields(self) -> FieldNames: return ('states', )

    @property
    def tracefields(self) -> FieldNames: return ('decaytrace', 'embedids', 'embedrows')

    @property
    def dynamicfields(self) -> FieldNames: return ('embedids', 'embedrows')

    def probe(self) -> mx.array: return mx.zeros_like(self.states)

    def features(self, x: mx.array) -> mx.array: return self.states

    def __call__(self, inputs: Fields, probe: mx.array) -> FwdOutput:
        decay = mx.sigmoid(self.decay)
        state = (decay * self.states) + inputs['enc'] + probe
        pred = inputs['x'] + self.silu(self.weights(self.norm(state)))

        return FwdOutput(pred, {'states': state}, {'decay': decay})

    def grads(self, inputs: BwdInput, grads: GradTree, probegrad: mx.array) -> BwdOutput:
        token = int(inputs.token.item())   # the token array is built from a Python int: no GPU wait
        decay = inputs.saved['decay']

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
        return BwdOutput(
            grads,
            {'decaytrace': decaytrace, 'embedids': ids, 'embedrows': rows},
            EncoderGrad(self.embedids, enc_rows)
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
        validation.require(all(0 <= value < self.config.core.vocab for value in values), 'tmt0 embedding trace id outside vocabulary')

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)

        super().restore(fields)

        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None

    def dense_embedtrace(self) -> mx.array:
        return mx.zeros((self.config.core.vocab, self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

class CEOnlyLoss(Loss):
    nll = 'ce'

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        output, target = fields['output'], fields['target']

        if target is not None: metrics['ce'] = -output[target] + mx.logsumexp(output)
        else: metrics['ce'] = mx.array(0.0)

        return metrics['ce']

class TMT0Loss(Loss):
    nll = 'crossentropy'

    def loss(self, fields: Fields, metrics: Fields) -> mx.array:
        x, output, target, target_emb = fields['x'], fields['output'], fields['target'], fields['target_emb']

        loss = metrics['variance'] = mx.maximum(0.0, 1.0 - mx.sqrt(mx.var(x) + 1e-4))
        
        metrics['latentpred'] = mx.mean(mx.square(x - target_emb))
        metrics['crossentropy'] = -output[target] + mx.logsumexp(output)

        loss = loss + metrics['latentpred']
        loss = loss - output[target] + mx.logsumexp(output) # keep this order - reyvvon

        return loss

# register

BLOCKS: dict[str, Entry] = {
    'tmt0': Entry(TMT0Block, 'Mamba-inspired recurrent trace unit block.')
}

LOSSES: dict[str, Entry] = {
    'ceonly': Entry(CEOnlyLoss, 'Crossentropy loss.'),
    'tmt0': Entry(TMT0Loss, 'Combination of crossentropy, variance, and latent prediction loss.')
}