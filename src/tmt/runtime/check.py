'''Contracts every block and loss should meet, checked on a short byte sequence before any long run.'''
from __future__ import annotations

import mlx.core as mx
import mlx.utils as util

from tmt.model import blocks, losses, model, tokenizers

from tmt.runtime import benchmark, checkpoint

from tmt.util import validation, configs, progress
from tmt.util.base import errors, texts

import inspect
import math
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Literal, NamedTuple

SEED = 0
SEQUENCE = b'abcabd abcabd xyz abc'

type Gradients = dict[str, mx.array]

class Finding(NamedTuple):
    status: Literal['ok', 'fail', 'info']
    text: str

def build(config: configs.Config, merges: tokenizers.Merges | None = None, seed: int = SEED) -> model.Model:
    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        return model.Model(config, merges)

@contextmanager
def captured_gradients(m: model.Model) -> Generator[list[Gradients], None, None]:
    '''Collects the gradients each training step hands the optimizer.'''
    captured = []
    apply = m.optimizer.apply

    def capture(target, grads, *args):
        captured.append(dict(util.tree_flatten(grads)))
        apply(target, grads, *args)

    m.optimizer.apply = capture
    try: yield captured
    finally: m.optimizer.apply = apply

def forward(m: model.Model, tokens: list[int]) -> list[mx.array]:
    '''The logits of a frozen pass over the tokens.'''
    outputs = []
    for token in tokens:
        _, (logits, _) = m.step(mx.array(token), frozen = True)
        outputs.append(logits)

    m.evaluate()
    return outputs

def require_close(actual: list[mx.array], expected: list[mx.array], message: str) -> None:
    validation.require(all(mx.allclose(a, e, rtol = 1e-5, atol = 1e-6).item() for a, e in zip(actual, expected)), message)

# contracts

def train(m: model.Model, tokens: list[int]) -> list[str]:
    '''Trains on each pair of tokens and requires finite outputs, losses and gradients.

    Returns the parameters that never had a nonzero gradient.'''

    unused: set[str] | None = None

    with captured_gradients(m) as captured:
        for current, target in zip(tokens, tokens[1:]):
            loss, (output, _) = m.train_step(model.ModelInputs(current, target, False))

            validation.array_shape(output, (m.config.core.vocab, ), output.dtype, 'Model output')
            validation.require(math.isfinite(loss.item()), f'Loss is {loss.item()}')

            grads = captured.pop()
            for name, value in grads.items():
                validation.require(mx.all(mx.isfinite(value)).item(), f'Gradient of {name} is not finite')

            zero = {name for name, value in grads.items() if not mx.any(value != 0).item()}
            unused = zero if unused is None else unused & zero

    return sorted(unused or ())

def reset_repeats(m: model.Model, tokens: list[int]) -> None:
    '''After a reset, the same input gives the same output, whatever came before.'''
    m.reset()
    first = forward(m, tokens)
    forward(m, tokens)

    m.reset()
    require_close(forward(m, tokens), first, 'Output after reset depends on what came before it')

def frozen_step_keeps_traces(m: model.Model, tokens: list[int]) -> None:
    '''A frozen step moves states only: no parameters and no traces.'''
    def fixed() -> dict[str, mx.array]:
        kept = {f'parameters.{name}': mx.array(value) for name, value in util.tree_flatten(m.trainable_parameters())}
        for index, block in enumerate(m.blocks):
            for name in block.tracefields: kept[f'blocks.{index}.{name}'] = mx.array(getattr(block, name))

        return kept

    before = fixed()
    forward(m, tokens)

    changed = [
        name for name, value in fixed().items()
        if value.shape != before[name].shape or not mx.array_equal(value, before[name]).item()
    ]
    validation.require(not changed, f'A frozen step changed {', '.join(changed)}')

def restore_rewinds(m: model.Model, tokens: list[int]) -> None:
    '''Restoring a snapshot puts the model back where it was.'''
    saved = m.snapshot()
    first = forward(m, tokens)

    m.restore(saved)
    again = forward(m, tokens)
    m.restore(saved)

    require_close(again, first, 'Output after restoring a snapshot differs from the first pass')

def checkpoint_round_trip(m: model.Model, tokens: list[int]) -> None:
    '''A saved and loaded model gives the same output and trains the same.'''
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'check.safetensors'
        checkpoint.save(path, m, m.config, m.tokenizer.mergelist())
        loaded, _ = checkpoint.load(path)

    saved = m.snapshot()
    require_close(forward(loaded, tokens), forward(m, tokens), 'Output differs after saving and loading')

    m.restore(saved)
    loaded.restore(saved)

    pair = model.ModelInputs(tokens[0], tokens[1], False)
    actual, expected = loaded.train_step(pair)[0].item(), m.train_step(pair)[0].item()
    validation.require(math.isclose(actual, expected, rel_tol = 1e-5), f'Loss after loading is {actual}, expected {expected}')

# traces

def bptt_last_loss(m: model.Model, tokens: list[int]) -> Gradients:
    '''The last step's gradient by full backpropagation through time, through the model's own forward pass.

    Each block's state is carried to the next step as is, without the stop_gradient that Block.commit applies.'''

    saved = m.snapshot()
    m.reset()
    initial = [{name: mx.array(getattr(block, name)) for name in block.statefields} for block in m.blocks]

    def assign(states: list[dict[str, mx.array]]) -> None:
        for block, fields in zip(m.blocks, states):
            for name, value in fields.items(): setattr(block, name, value)

    def last_loss(params):
        m.update(params)
        assign(initial)

        for token in tokens[:-1]:
            (x, states, _), (output, _) = m.step(mx.array(token))
            assign(states)

        target = mx.array(tokens[-1])
        fields = {'x': x, 'output': output, 'target': target, 'target_emb': mx.stop_gradient(m.encoder(target))}
        return m.loss.loss(fields, {})

    params = m.trainable_parameters()
    grads = mx.grad(last_loss)(params)

    m.update(params)
    m.restore(saved)
    return dict(util.tree_flatten(grads))

def trace_similarity(config: configs.Config, merges: tokenizers.Merges | None, data: bytes = SEQUENCE) -> dict[str, float]:
    '''The cosine similarity, by parameter, of the gradient the blocks' traces give and the exact one.

    The learning rate is zero, so both are taken at the same weights.'''

    frozen = configs.override(config, {('hparams', 'opt', 'rate'): 0.0})
    m = build(frozen, merges)
    tokens = list(m.tokenizer.encode(data))

    with captured_gradients(m) as captured:
        for current, target in zip(tokens, tokens[1:]): m.train_step(model.ModelInputs(current, target, False))

    exact = bptt_last_loss(m, tokens)
    similarity = {}

    for name, online in captured[-1].items():
        a, b = online.flatten(), exact[name].flatten()
        norms = (mx.linalg.norm(a) * mx.linalg.norm(b)).item()

        if norms: similarity[name] = mx.sum(a * b).item() / norms
        else: similarity[name] = 1.0 if not mx.any(a != b).item() else 0.0

    return similarity

# report

def describe(error: Exception) -> str:
    if isinstance(error, errors.TMTError): text = error.plain()
    else: text = f'{type(error).__name__}: {error}'

    return ' '.join(texts.unwrap(' '.join([text, *getattr(error, '__notes__', [])])).split())

def preflight(
    config: configs.Config, merges: tokenizers.Merges | None, seed: int, held: list[list[bytes]] = []
) -> int:
    '''Builds a sweep candidate, trains two steps and returns its parameter count.

    Each held-out set also has to keep a target to score once the candidate's tokenizer has read it.'''

    m = build(config, merges, seed)
    for documents in held:
        encoded = [m.tokenizer.encode(document) for document in documents]
        validation.require(benchmark.bpb_targets(m, documents, encoded), 'Held-out data has no next-token target after tokenization')

    train(m, list(m.tokenizer.encode(SEQUENCE))[:3])

    return m.count()

def sources(config: configs.Config) -> dict[str, str]:
    '''The file each block and the loss were loaded from, which exposes a stale install.'''
    classes = {name: blocks.BLOCKS[name].cls for name in config.stack}
    classes[f'loss {config.modules.loss}'] = losses.LOSSES[config.modules.loss].cls

    files = {}
    for name, cls in classes.items():
        try: files[name] = inspect.getfile(cls)
        except (OSError, TypeError): files[name] = 'unknown'

    return files

def speed(m: model.Model, tokens: list[int], steps: int, callback: progress.Callback) -> float:
    '''Training updates per second, after untimed steps that pay for compilation and warm up the device.'''
    warmup = steps // 4 + 3
    last = len(tokens) - 1
    pairs = [model.ModelInputs(tokens[i % last], tokens[i % last + 1], False) for i in range(warmup + steps)]

    m.reset()
    for pair in pairs[:warmup]: m.train_step(pair)[0].item()

    start = time.perf_counter()
    for done, pair in enumerate(pairs[warmup:], 1):
        m.train_step(pair)[0].item()
        callback(progress.Progress(count = progress.Count('step', done, steps)))

    return steps / (time.perf_counter() - start)

def check(
    config: configs.Config, merges: tokenizers.Merges | None = None, steps: int = 256, traces: bool = False,
    callback: progress.Callback = progress.ignore
) -> dict[str, Any]:
    validation.positive(steps, 'Check steps')

    result: dict[str, Any] = {
        'stack': list(config.stack), 'pattern': list(config.modules.block), 'loss': config.modules.loss, 'findings': []
    }
    findings: list[Finding] = result['findings']

    def attempt(name: str, contract) -> Any:
        callback(progress.Progress(name))

        try: return contract()
        except Exception as error:
            findings.append(Finding('fail', f'{name}: {describe(error)}'))
            return None

    m = attempt('building the model', lambda: build(config, merges))
    if m is None: return result

    result['sources'] = sources(m.config)

    def size(part) -> int: return sum(value.size for _, value in util.tree_flatten(part.trainable_parameters()))
    result['params'] = {
        'total': m.count(), 'encoder': size(m.encoder),
        'blocks': sum(map(size, m.blocks)), 'decoder': size(m.decoder)
    }

    tokens = list(m.tokenizer.encode(SEQUENCE))

    unused = attempt('training', lambda: train(m, tokens))
    if unused is None: return result

    findings.append(Finding('ok', 'output shapes, finite loss and gradients'))
    if unused: findings.append(Finding('fail', f'no gradient: {', '.join(unused)}'))

    passed = []
    for name, contract in (
        ('reset', reset_repeats), ('frozen step', frozen_step_keeps_traces),
        ('snapshot/restore', restore_rewinds), ('checkpoint round trip', checkpoint_round_trip)
    ):
        before = len(findings)
        attempt(name, lambda: contract(m, tokens))
        if len(findings) == before: passed.append(name)

    if passed: findings.append(Finding('ok', ', '.join(passed)))

    mx.reset_peak_memory()
    rate = attempt('measuring speed', lambda: speed(build(config, merges), tokens, steps, callback))
    if rate is not None: result.update(updates_per_sec = rate, peak_memory = mx.get_peak_memory())

    if traces:
        similarity = attempt('comparing traces', lambda: trace_similarity(m.config, merges))
        if similarity is not None: result['traces'] = similarity

    return result
