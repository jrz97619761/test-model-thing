from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as util

import math

from tmt.model import blocks, losses, tokenizers

from tmt.util import validation, configs
from tmt.util.base import types, errors

from typing import NamedTuple

# config

def validate(config: configs.Config) -> None:
    '''Checks what parsing cannot: the whole config, that its modules exist, and that each one's custom format is in config.custom.'''

    config.check()

    for name in config.modules.block:
        validation.key_exists(name, blocks.BLOCKS, 'config.modules.block')
        config.read(blocks.BLOCKS[name].cls.customtype, f'block {name!r}')

    validation.key_exists(config.modules.loss, losses.LOSSES, 'config.modules.loss')
    config.read(losses.LOSSES[config.modules.loss].cls.customtype, f'loss {config.modules.loss!r}')

def blame(error: Exception, name: str, layer: int) -> None:
    '''Names the block in an error raised while running it.'''
    if isinstance(error, errors.TMTError): error.message = f'Block {name!r} (layer {layer}): {error.message}'
    else: error.add_note(f'in block {name!r} (layer {layer})')

def classes(config: configs.Config) -> dict[str, type]:
    used = {name: blocks.BLOCKS[name].cls for name in config.stack}
    used[f'loss:{config.modules.loss}'] = losses.LOSSES[config.modules.loss].cls

    return used

# model

class ModelInputs(NamedTuple):
    current: int
    target: int
    end: bool  # current is the document's last token, so the target is the stop token

class Encoder(nn.Module):
    def __init__(self, config: configs.Config) -> None:
        super().__init__()
        self.embed = nn.Embedding(config.core.vocab, config.core.dim)

    def __call__(self, x: mx.array) -> mx.array: return self.embed(x)

class Decoder(nn.Module):
    def __init__(self, config: configs.Config) -> None:
        super().__init__()
        self.decode = nn.Linear(config.core.dim, config.core.vocab)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.decode(x)
        return logits, mx.softmax(logits)[256:257]

class Optimizer:
    def __init__(self, config: configs.Config) -> None:
        self.config = config
        
        self.opt = opt.AdamW(learning_rate = self.lr)
        self.compiled = None

    def lr(self, step: mx.array) -> mx.array:
        schedule = self.config.hparams.opt

        progress = mx.clip(
            (step.astype(mx.float32) + 1.0 - float(schedule.lower))
            / float(schedule.upper - schedule.lower),
            0.0, 1.0
        )

        if schedule.warmup is None: return schedule.rate * (1.0 - 0.9 * progress)

        peak = float(schedule.rate)
        warmup = float(schedule.warmup)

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
        # the tokenizer decides the vocabulary; a config that names one has to agree with it
        if config.core.vocab is None: config = config.replace('core', vocab = self.tokenizer.size)
        validation.require(
            config.core.vocab == self.tokenizer.size,
            f'config.core.vocab is {config.core.vocab}, but the tokenizer has {self.tokenizer.size} tokens'
        )

        validate(config)
        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        self.optimizer = Optimizer(config)

        self.blocks: list[blocks.Block] = [blocks.BLOCKS[name].cls(config) for name in config.stack]
        self.loss: losses.Loss = losses.LOSSES[config.modules.loss].cls(config)

        for block in self.blocks:
            validation.instance(block, blocks.Block, 'block')
            block.create_schema()

        validation.instance(self.loss, losses.Loss, 'loss')

        mx.eval(self.parameters())

    # utility

    @property
    def opt_step(self) -> int: return int(self.optimizer.opt.state['step'].item())

    def count(self) -> int:
        return sum(value.size for _, value in util.tree_flatten(self.trainable_parameters()))

    def evaluate(self) -> None:
        for block in self.blocks: block.evaluate()

    def reset(self) -> None:
        for block in self.blocks: block.reset()
        self.evaluate()

    def snapshot(self) -> list[types.Fields]:
        return [block.snapshot() for block in self.blocks]

    def restore(self, snapshot: list[types.Fields]):
        validation.iterable_length(snapshot, self.blocks, 'Model snapshot')

        for block, fields in zip(self.blocks, snapshot):
            block.validate(block.fields(), fields)
            block.validate_runtime(fields)
        for block, fields in zip(self.blocks, snapshot): block.restore(fields)

    # train and inference

    def sample(self, output: mx.array, key: mx.array | None = None) -> mx.array:
        probs = mx.softmax(output)
        entropy = -mx.sum(probs * mx.log(probs + 1e-8)) / mx.log(mx.array(float(self.config.core.vocab)))

        temp = self.config.hparams.temp
        temp = mx.maximum(0.1, temp * (1.0 - temp * entropy)).item()
        return mx.random.categorical(output / temp, key = key)

    def step(self, byte: mx.array, probes: list[mx.array] = [], frozen: bool = False) -> tuple[blocks.FwdOutput, tuple[mx.array, mx.array]]:
        x = enc = self.encoder(byte)
        states, saved = [], []

        if not probes: probes = [block.probe() for block in self.blocks]
        for i, block in enumerate(self.blocks):
            try:
                (x, state, kept) = block({'enc': enc, 'x': x}, probes[i])
                block.validate_output(x, enc, state)

                if frozen: block.commit(state, {})

            except Exception as error:
                blame(error, self.config.stack[i], i)
                raise

            states.append(state)
            saved.append(kept)

        return blocks.FwdOutput(x, states, saved), self.decoder(x)

    def train_step(self, inputs: ModelInputs, metrics: dict[str, float] | None = None) -> tuple[mx.array, ...]:
        current, target, _ = inputs

        byte = mx.array(current)
        params = self.trainable_parameters()

        def fwd(params, probes: list[mx.array]):
            self.update(params)
            (x, states, saved), (output, stop) = self.step(byte, probes)

            terms = {}
            tgt = mx.array(target)

            loss = self.loss.loss({
                'x': x, 'output': output,
                'target': tgt, 'target_emb': mx.stop_gradient(self.encoder(tgt))
            }, terms)

            return loss, (states, saved, output, stop, terms)

        (loss, (states, saved, output, stop, terms)), (grads, probegrads) = (
            mx.value_and_grad(fwd, argnums = (0, 1))(
                params, [block.probe() for block in self.blocks]
            )
        )

        self.update(params)

        for i, block in enumerate(self.blocks):
            try:
                grad = grads['blocks'][i]
                templates = dict(util.tree_flatten(grad))

                adjusted, traces, encoder = block.grads(blocks.BwdInput(byte, states[i], saved[i]), grad, probegrads[i])
                validation.arrays_match(dict(util.tree_flatten(adjusted)), templates, 'adjusted gradient')

                grads['blocks'][i] = adjusted

                if encoder is not None:
                    validation.instance(encoder, blocks.EncoderGrad, 'encoder gradient')
                    ids, rows = encoder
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

            except Exception as error:
                blame(error, self.config.stack[i], i)
                raise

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