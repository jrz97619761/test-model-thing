from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as util

import math
from typing import Any, ClassVar, NamedTuple

from tmt.util import validation, configs
from tmt.util.base.types import Entry, Fields

# types

type GradValue = mx.array | dict[str, GradValue] | list[GradValue]
type GradTree = dict[str, GradValue]

type FieldNames = tuple[str, ...]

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

# base classes

class Block(nn.Module):
    customtype: ClassVar[type[configs.CustomConfig] | None] = None  # the config.custom format this block reads, if any

    def __init__(self, config: configs.Config) -> None:
        super().__init__()

        self.config = config
        self.custom = config.read(self.customtype, 'block')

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
        validation.Value(self.statefields, 'Block state fields').instance(tuple)
        validation.Value(self.tracefields, 'Block trace fields').instance(tuple)

        for name in self.fields():
            validation.String(name, 'Block field name').public()

        validation.Iterable(self.fields(), 'Unique block fields').unique()

        validation.Iterable(self.dynamicfields, 'Block dynamic fields').instance(tuple).each(validation.Value().one_of(self.tracefields))

        self.schema = {}
        trainable = dict(util.tree_flatten(self.trainable_parameters()))

        for name in self.fields():
            value = getattr(self, name, None)

            validation.Array(value, f'Block field name \'{name}\'')
            validation.Value(name, 'Frozen block field name').not_in(trainable)

            shape = value.shape
            if name in self.dynamicfields:
                validation.Number(len(shape), 'Dynamic block field axis count').at_least(1)
                shape = (None, *shape[1:])
            self.schema[name] = (shape, value.dtype)

        return self.schema

    def validate(self, names: FieldNames, fields: Fields, strict: bool = True):
        if not strict and not fields: return

        validation.Mapping(fields, 'Block field names and values').keys(names)
        if self.schema is None: self.create_schema()

        for name, value in fields.items():
            shape, dtype = self.schema[name]
            validation.Array(value, f'Block field name \'{name}\'').shape(shape).dtype(dtype)

    def validate_output(self, x: mx.array, enc: mx.array, states: Fields):
        validation.Array(x, 'Block output x').like(enc)
        self.validate(self.statefields, states)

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

            validation.Value(len(self._slots), 'TMT0 embedding trace IDs and token slots').equals(self.embedids.shape[0])
            validation.Value(len(self._slots), 'TMT0 embedding trace rows and token slots').equals(self.embedrows.shape[0])

    def reset(self) -> None:
        super().reset()
        self._slots = {}
        self._pending = None

    def validate_runtime(self, fields: Fields) -> None:
        ids, rows = fields['embedids'], fields['embedrows']
        validation.Value(ids.shape[0], 'TMT0 embedding trace IDs and rows').equals(rows.shape[0])

        validation.Iterable(ids.tolist(), 'Unique TMT0 embedding trace IDs').unique().each(
            validation.Number().at_least(0).less_than(self.config.core.vocab)
        )

    def restore(self, fields: Fields) -> None:
        self.validate(self.fields(), fields)
        self.validate_runtime(fields)

        super().restore(fields)

        self._slots = {value: index for index, value in enumerate(self.embedids.tolist())}
        self._pending = None

    def dense_embedtrace(self) -> mx.array:
        return mx.zeros((self.config.core.vocab, self.embedrows.shape[1])).at[self.embedids].add(self.embedrows)

# register

BLOCKS: dict[str, Entry] = {
    'tmt0': Entry(TMT0Block, 'Mamba-inspired recurrent trace unit block.')
}
