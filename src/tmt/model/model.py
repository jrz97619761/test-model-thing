from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import tmt.model.blocks as blocks
import tmt.model.tokenizers as tokenizers
import tmt.util.validation as validation

from typing import Any

type ModelInputs = tuple[int, int, bool]

class Encoder(nn.Module):
    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        super().__init__()
        self.embed = nn.Embedding(aux['vocab'], config['dim'])

    def __call__(self, x: mx.array) -> mx.array: return self.embed(x)

class Decoder(nn.Module):
    def __init__(self, config: blocks.Config, aux: blocks.Config, encoder: Encoder | None = None) -> None:
        super().__init__()

        # tied: logits reuse the encoder table, read at call time so traced parameter updates apply.
        # The getter is a plain attribute, so the shared table appears once in the parameter tree.
        if encoder is None: self.decode = nn.Linear(config['dim'], aux['vocab'])
        else:
            self.bias = mx.zeros((aux['vocab'], ))
            self._table = lambda: encoder.embed.weight

    @property
    def tied(self) -> bool: return 'decode' not in self

    def logits(self, x: mx.array) -> mx.array:
        return x @ self._table().T + self.bias if self.tied else self.decode(x)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.logits(x)
        return logits, mx.softmax(logits)[256:257]

class Optimizer:
    def __init__(self, config: blocks.Config, aux: blocks.Config) -> None:
        self.config = config
        self.aux = aux

        self.opt = opt.AdamW(learning_rate = self.lr)
        self.compiled = None

    def lr(self, step: mx.array) -> mx.array:
        progress = mx.clip(
            (step.astype(mx.float32) + 1.0 - float(self.config['lr'][0]))
            / float(self.config['lr'][1] - self.config['lr'][0]),
            0.0, 1.0
        )
        return self.config['lr'][2] * (1.0 - 0.9 * progress)

    def apply(self, model: Model, grads: blocks.GradTree, *pending: mx.array, wait: bool = True) -> None:
        if self.compiled is None:
            self.opt.update(model, grads)
            self.evaluate(model, *pending, wait = wait)

            def update(params, gradients):
                return self.opt.apply_gradients(gradients, params)

            self.compiled = mx.compile(update, inputs = [self.opt.state], outputs = [self.opt.state])

        else:
            model.update(self.compiled(model.trainable_parameters(), grads))
            self.evaluate(model, *pending, wait = wait)

    def evaluate(self, model: Model, *pending: mx.array, wait: bool = True) -> None:
        # without waiting, the GPU runs the update while the caller builds the next one; reading a result waits for it
        (mx.eval if wait else mx.async_eval)(model.parameters(), self.opt.state, *pending)

class Model(nn.Module):
    def __init__(self, config: blocks.Config, merges: tokenizers.Merges | None = None) -> None:
        super().__init__()

        self.tokenizer = tokenizers.Tokenizer() if merges is None else tokenizers.BPE(merges)
        self.config = config

        self.aux: blocks.Config = {'vocab': self.tokenizer.size}
        self.batch_size: int | None = None
        self._batch_grads: Any = None

        validation.key_exists(config['block'], blocks.BLOCKS)
        validation.key_exists(config['loss'], blocks.LOSSES)

        tie = config.get('tie', False)
        validation.instance(tie, bool, 'config key \'tie\'')

        self.encoder = Encoder(config, self.aux)
        self.decoder = Decoder(config, self.aux, self.encoder if tie else None)

        self.optimizer = Optimizer(config, self.aux)

        self.blocks: list[blocks.Block] = [blocks.BLOCKS[config['block']](config, self.aux) for _ in range(config['layers'])]
        self.loss: blocks.Loss = blocks.LOSSES[config['loss']](config, self.aux)

        for block in self.blocks:
            validation.instance(block, blocks.Block, 'block')
            block.create_schema()

        validation.instance(self.loss, blocks.Loss, 'loss')

        mx.eval(self.parameters())

    # utility

    def count(self) -> int:
        return sum(value.size for _, value in util.tree_flatten(self.trainable_parameters()))

    def evaluate(self) -> None:
        for block in self.blocks: block.evaluate()

    def reset(self) -> None:
        for block in self.blocks: block.reset()
        self.evaluate()

    def snapshot(self) -> list[blocks.Fields]:
        return [block.snapshot() for block in self.blocks]

    def restore(self, snapshot: list[blocks.Fields]):
        validation.iterable_length(snapshot, self.blocks, 'model snapshot')

        for block, fields in zip(self.blocks, snapshot):
            block.validate(block.fields(), fields)
            block.validate_runtime(fields)
        for block, fields in zip(self.blocks, snapshot): block.restore(fields)

    # train and inference

    def sample(self, output: mx.array, key: mx.array | None = None) -> mx.array:
        probs = mx.softmax(output)
        entropy = -mx.sum(probs * mx.log(probs + 1e-8)) / mx.log(mx.array(float(self.aux['vocab'])))

        temp = mx.maximum(0.1, self.config['temp'] * (1.0 - self.config['temp'] * entropy)).item()
        return mx.random.categorical(output / temp, key = key)

    def step(self, byte: mx.array, probes: list[mx.array] = [], frozen: bool = False) -> tuple[blocks.FwdOutput, tuple[mx.array, mx.array]]:
        x = enc = self.encoder(byte)
        states, auxiliary = [], []

        if not probes: probes = [block.probe() for block in self.blocks]
        for i, block in enumerate(self.blocks):
            (x, state, aux) = block({'enc': enc, 'x': x}, probes[i])
            block.validate_output(x, enc, state)

            if frozen: block.commit(state, {})

            states.append(state)
            auxiliary.append(aux)

        return (x, states, auxiliary), self.decoder(x)

    def train_step(self, inputs: ModelInputs, metrics: dict[str, float] | None = None) -> tuple[mx.array, ...]:
        current, target, _ = inputs

        byte = mx.array(current)
        params = self.trainable_parameters()

        def fwd(params, probes: list[mx.array]):
            self.update(params)
            (x, states, auxiliary), (output, stop) = self.step(byte, probes)

            terms = {}
            tgt = mx.array(target)

            loss = self.loss.loss({
                'x': x, 'output': output,
                'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
            }, terms)

            return loss, (states, auxiliary, output, stop, terms)

        (loss, (states, auxiliary, output, stop, terms)), (grads, probegrads) = (
            mx.value_and_grad(fwd, argnums = (0, 1))(
                params, [block.probe() for block in self.blocks]
            )
        )

        self.update(params)

        for i, block in enumerate(self.blocks):
            grad = grads['blocks'][i]
            templates = dict(util.tree_flatten(grad))

            adjusted, traces, aux = block.grads((byte, states[i], auxiliary[i]), grad, probegrads[i])
            self.merge_grads(grads, i, templates, adjusted, aux)

            block.commit(states[i], traces)

        self.evaluate()

        mx.eval(loss, *terms.values())
        if metrics is not None: metrics.update({name: float(value.item()) for name, value in terms.items()})

        self.optimizer.apply(self, grads)
        return loss, (output, stop)

    def merge_grads(
        self, grads: blocks.GradTree, i: int, templates: dict[str, mx.array], adjusted: blocks.GradTree, aux: blocks.Fields,
        sparse: list[tuple[mx.array, mx.array]] | None = None
    ) -> None:
        validation.arrays_match(dict(util.tree_flatten(adjusted)), templates, 'adjusted gradient')

        grads['blocks'][i] = adjusted

        if aux.get('encoder') is not None:
            validation.array_match(aux['encoder'], grads['encoder']['embed']['weight'], 'encoder gradient')
            grads['encoder']['embed']['weight'] += aux['encoder']

        ids, rows = aux.get('encoder_ids'), aux.get('encoder_rows')
        if ids is not None or rows is not None:
            weight = grads['encoder']['embed']['weight']

            validation.array(ids)
            validation.array(rows)
            validation.require(ids.ndim == 1 and ids.dtype == mx.int32, 'sparse encoder gradient ids should be a 1D int32 array')
            validation.array_shape(rows, (ids.shape[0], weight.shape[1]), weight.dtype, 'sparse encoder gradient rows')

            if sparse is not None: sparse.append((ids, rows))
            else: grads['encoder']['embed']['weight'] = weight.at[ids].add(rows)

    # batched training: one optimizer update over parallel streams, averaging the per-stream objective

    def batch_begin(self, size: int) -> None:
        for block in self.blocks: block.batch_begin(size)
        self.batch_size = size
        self._batch_grads = self.batch_grads_fn(size)

    def batch_end(self) -> None:
        for block in self.blocks: block.batch_end()
        self.batch_size = None
        self._batch_grads = None

    def batch_grads_fn(self, size: int) -> Any:
        def grads(params, probes: list[mx.array], tokens: mx.array, tgt: mx.array, weight: mx.array):
            def fwd(params, probes: list[mx.array]):
                self.update(params)

                x = enc = self.encoder(tokens)
                states, auxiliary = [], []

                for i, block in enumerate(self.blocks):
                    (x, state, aux) = block.batch_call({'enc': enc, 'x': x}, probes[i])
                    validation.array_match(x, enc, 'batched model block output x')
                    block.validate_batch(size, block.statefields, state)

                    states.append(state)
                    auxiliary.append(aux)

                output = self.decoder.logits(x)
                terms = {}

                loss, nll = self.loss.batch_loss({
                    'x': x, 'output': output, 'weight': weight,
                    'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
                }, terms)
                validation.array_shape(nll, (size, ), mx.float32, 'batched loss per-row nll')

                return loss, (states, auxiliary, nll, terms)

            return mx.value_and_grad(fwd, argnums = (0, 1))(params, probes)

        # when every block names what its batched forward reads, compile forward and backward once per batch size:
        # each call then replays the traced graph instead of rebuilding it, and its elementwise work fuses
        inputs = [block.batch_inputs() for block in self.blocks]
        if all(value is not None for value in inputs): return mx.compile(grads, inputs = inputs)
        return grads

    def batch_reset(self, rows: list[int]) -> None:
        for block in self.blocks: block.batch_reset(rows)

    def batch_train_step(
        self, currents: list[int], targets: list[int], weights: list[float], metrics: dict[str, float] | None = None
    ) -> tuple[mx.array, list[float]]:
        loss, nll, terms = self.batch_dispatch(currents, targets, weights, wait = True)
        if metrics is not None: metrics.update({name: float(value.item()) for name, value in terms.items()})

        return loss, nll.tolist()

    def batch_dispatch(
        self, currents: list[int], targets: list[int], weights: list[float], wait: bool = False
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Queue one batched update and return its loss, per-row nll and loss terms. By default this does not wait for
        the GPU: the caller can build the next update while this one runs, and reading a result waits for this one."""
        size = self.batch_size
        validation.require(size is not None, 'batched training needs batch_begin first')
        for name, values in (('currents', currents), ('targets', targets), ('weights', weights)):
            validation.require(len(values) == size, f'batched {name} should have {size} rows')

        tokens = mx.array(currents, dtype = mx.int32)
        tgt = mx.array(targets, dtype = mx.int32)
        weight = mx.array(weights, dtype = mx.float32)
        params = self.trainable_parameters()

        try:
            (loss, (states, auxiliary, nll, terms)), (grads, probegrads) = (
                self._batch_grads(params, [block.batch_probe() for block in self.blocks], tokens, tgt, weight)
            )

        # tracing leaves placeholder parameters in the model, including when a validation inside the trace fails
        finally: self.update(params)

        sparse: list[tuple[mx.array, mx.array]] = []

        for i, block in enumerate(self.blocks):
            grad = grads['blocks'][i]
            templates = dict(util.tree_flatten(grad))

            adjusted, traces, aux = block.batch_grads(currents, (tokens, states[i], auxiliary[i]), grad, probegrads[i])
            self.merge_grads(grads, i, templates, adjusted, aux, sparse)

            block.batch_commit(states[i], traces)

        # scatter layer by layer in block order so a single stream sums exactly like train_step
        for ids, rows in sparse: grads['encoder']['embed']['weight'] = grads['encoder']['embed']['weight'].at[ids].add(rows)

        # one evaluation per update: parameters, optimizer state, block runtime state, and metrics together
        self.optimizer.apply(
            self, grads, loss, nll, *terms.values(), *(field for block in self.blocks for field in block.batch_fields()),
            wait = wait
        )

        return loss, nll, terms

    def __call__(self, inputs: ModelInputs, frozen: bool) -> tuple[mx.array, ...]:
        if frozen:
            _, (output, stop) = self.step(mx.array(inputs[0]), frozen = True)
            self.evaluate()
        else: _, (output, stop) = self.train_step(inputs)

        return self.sample(output).item(), stop.item()