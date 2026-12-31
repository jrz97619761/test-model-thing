from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import math

from tmt.model import blocks, tokenizers

from tmt.util import validation, configs

from typing import NamedTuple

class ModelInputs(NamedTuple):
    current: int
    target: int
    end: bool  # current is the document's last token, so the target is the stop token

class Encoder(nn.Module):
    def __init__(self, config: configs.Config, aux: configs.Config) -> None:
        super().__init__()
        self.embed = nn.Embedding(aux['vocab'], config['dim'])

    def __call__(self, x: mx.array) -> mx.array: return self.embed(x)

class Decoder(nn.Module):
    def __init__(self, config: configs.Config, aux: configs.Config) -> None:
        super().__init__()
        self.decode = nn.Linear(config['dim'], aux['vocab'])

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.decode(x)
        return logits, mx.softmax(logits)[256:257]

class Optimizer:
    def __init__(self, config: configs.Config, aux: configs.Config) -> None:
        self.config = config
        self.aux = aux

        schedule = config['lr']
        if len(schedule) == 4:
            warmup = schedule[3]

            validation.instance(warmup, int, 'learning rate warmup steps')
            validation.require(not isinstance(warmup, bool), 'learning rate warmup steps cannot be boolean')
            validation.require(
                0 <= warmup < schedule[1],
                f'learning rate warmup steps should be between 0 and {schedule[1]}'
            )

        self.opt = opt.AdamW(learning_rate = self.lr)
        self.compiled = None

    def lr(self, step: mx.array) -> mx.array:
        schedule = self.config['lr']

        progress = mx.clip(
            (step.astype(mx.float32) + 1.0 - float(schedule[0]))
            / float(schedule[1] - schedule[0]),
            0.0, 1.0
        )

        if len(schedule) == 3: return schedule[2] * (1.0 - 0.9 * progress)

        peak = float(schedule[2])
        warmup = float(schedule[3])

        decayed = peak * (0.1 + 0.45 * (1.0 + mx.cos(math.pi * progress)))
        if warmup <= 0.0: return decayed

        steps = step.astype(mx.float32) + 1.0
        return mx.where(steps <= warmup, peak * steps / warmup, decayed)

    def apply(self, model: Model, grads: blocks.GradTree) -> None:
        if self.compiled is None:
            self.opt.update(model, grads)
            self.evaluate(model)

            def update(params, gradients):
                return self.opt.apply_gradients(gradients, params)

            self.compiled = mx.compile(update, inputs = [self.opt.state], outputs = [self.opt.state])

        else:
            model.update(self.compiled(model.trainable_parameters(), grads))
            self.evaluate(model)

    def evaluate(self, model: Model) -> None: mx.eval(model.parameters(), self.opt.state)

class Model(nn.Module):
    def __init__(self, config: configs.Config, merges: tokenizers.Merges | None = None) -> None:
        super().__init__()

        self.tokenizer = tokenizers.Tokenizer() if merges is None else tokenizers.BPE(merges)
        self.config = config

        self.aux: configs.Config = {'vocab': self.tokenizer.size}

        validation.key_exists(config['block'], blocks.BLOCKS)
        validation.key_exists(config['loss'], blocks.LOSSES)

        self.encoder = Encoder(config, self.aux)
        self.decoder = Decoder(config, self.aux)

        self.optimizer = Optimizer(config, self.aux)

        self.blocks: list[blocks.Block] = [blocks.BLOCKS[config['block']].cls(config, self.aux) for _ in range(config['layers'])]
        self.loss: blocks.Loss = blocks.LOSSES[config['loss']].cls(config, self.aux)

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
        validation.iterable_length(snapshot, self.blocks, 'Model snapshot')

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

        return blocks.FwdOutput(x, states, auxiliary), self.decoder(x)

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

            adjusted, traces, aux = block.grads(blocks.BwdInput(byte, states[i], auxiliary[i]), grad, probegrads[i])
            validation.arrays_match(dict(util.tree_flatten(adjusted)), templates, 'adjusted gradient')

            grads['blocks'][i] = adjusted

            if aux.get('encoder') is not None:
                validation.array_match(aux['encoder'], grads['encoder']['embed']['weight'], 'encoder gradient')
                grads['encoder']['embed']['weight'] += aux['encoder']

            ids, rows = aux.get('encoder_ids'), aux.get('encoder_rows')
            if ids is not None or rows is not None:
                weight: mx.array = grads['encoder']['embed']['weight']

                validation.array(ids)
                validation.array(rows)
                validation.expectall([
                    lambda: validation.bounded(ids.ndim, 'eq', 1, 'Sparse encoder gradient ID ndim'),
                    lambda: validation.equality(ids.dtype, mx.int32, 'Sparse encoder gradient ID dtype')
                ])
                validation.array_shape(rows, (ids.shape[0], weight.shape[1]), weight.dtype, 'Sparse encoder gradient rows')

                grads['encoder']['embed']['weight'] = weight.at[ids].add(rows)

            block.commit(states[i], traces)

        self.evaluate()

        mx.eval(loss, *terms.values())
        if metrics is not None: metrics.update({name: float(value.item()) for name, value in terms.items()})

        self.optimizer.apply(self, grads)
        return loss, (output, stop)

    def __call__(self, inputs: ModelInputs, frozen: bool) -> tuple[mx.array, ...]:
        if frozen:
            current, _, _ = inputs
            _, (output, stop) = self.step(mx.array(current), frozen = True)
            self.evaluate()
        else: _, (output, stop) = self.train_step(inputs)

        return self.sample(output).item(), stop.item()