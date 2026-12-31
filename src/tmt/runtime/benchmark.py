from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt

from tmt.util import validation, configs, files, progress, environment
from tmt.util.base import types, texts

from tmt.runtime import checkpoint
from tmt.model import model

import math
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

# CoLA

type CoLAData = list[tuple[bytes, int]]

class CoLAHead(nn.Module):
    def __init__(self, config: configs.Config) -> None:
        super().__init__()
        self.head = nn.Linear(config.core.dim, 2)
        self.opt = opt.AdamW(learning_rate = 1e-3)

    def __call__(self, x: mx.array) -> mx.array: return self.head(x)

    def loss(self, params, states: mx.array, label: int):
        self.update(params)
        choice = self(states)

        loss = nn.losses.cross_entropy(choice[None, :], mx.array([label])).mean()
        return loss, choice

def cola_row(line: str, row: int) -> tuple[bytes, int]:
    split = line.split('\t')

    validation.require(len(split) == 4, lambda: (
        f'CoLA row {row} should have 4 tab-separated columns (source, label, original label, sentence), not {len(split)}'
    ))
    _, raw_label, _, sentence = split

    with validation.trycatch(ValueError, f'CoLA row label \'{texts.escape(raw_label)}\' could not be converted to integer'):
        label = int(raw_label)

    validation.iterable_elements((label, ), (0, 1), 'CoLA row label')
    validation.iterable_nonempty(sentence.strip(), 'CoLA row sentence')

    return files.encode_text(sentence, f'CoLA row {row} sentence'), label

def cola_load(path: types.FilePath) -> CoLAData:
    data = []

    # reading in text mode turns \r\n and \r into \n, so splitting on \n keeps the file's own rows
    for row, line in enumerate(files.read_text(path).split('\n'), start = 1):
        if not line.strip(): continue
        with validation.from_file(path): data.append(cola_row(line, row))

    validation.bounded(len(data), 'ge', 2, 'CoLA data 4-column row count')
    return data

def cola_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    score = (tp * tn - fp * fn) / denominator if denominator != 0 else 0.0
    return score * 100

def cola_rollout(model: model.Model, sentence: bytes) -> mx.array:
    model.reset()
    for token in model.tokenizer.encode(sentence): (x, _, _), _ = model.step(mx.array(token), frozen = True)

    features = model.blocks[-1].features(x)
    validation.instance(features, mx.array, 'CoLA features')

    validation.equality(tuple(features.shape), (model.config.core.dim, ), 'CoLA features shape')

    model.evaluate()
    mx.eval(features)
    return features

def cola_score(
    model: model.Model, data: CoLAData, head: CoLAHead, train: bool,
    callback: progress.Callback = progress.ignore
) -> dict[str, Any]:
    tp = tn = fp = fn = 0

    for index, (sentence, label) in enumerate(data, 1):
        if len(sentence) == 0: continue
        state = cola_rollout(model, sentence)

        if train:
            (_, choice), grads = mx.value_and_grad(head.loss, argnums = 0)(
                head.trainable_parameters(), state, label
            )

            head.opt.update(head, grads)
            mx.eval(head.parameters(), head.opt.state)

        else: choice = head(state)
        pred = mx.argmax(choice).item()

        match (pred, label):
            case (1, 1): tp += 1
            case (0, 0): tn += 1
            case (1, 0): fp += 1
            case (0, 1): fn += 1

        callback(progress.Progress(count = progress.Count('sentence', index, len(data))))

    return {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'mcc': cola_mcc(tp, tn, fp, fn)}

# bpb

BPB_SENTENCES: tuple[bytes, ...] = (
    b'The small boat crossed the lake before sunset. A light shone from the shore. '
    b'The crew followed the light and reached the dock. By morning, the boat was ready '
    b'for another trip across the lake.\n',
    b'The key is amber. Keep the key while you read the next sentences. '
    b'A bird sits on the fence. A train passes the station. Rain falls on the roof. '
    b'The key is still amber.\n',
    b'Raw bytes: \x00\xff\nUTF-8: caf\xc3\xa9 \xf0\x9f\x98\x80\r\n',
)

BPB_WINDOWS: tuple[int, ...] = (1, 8, 32, 128)

class BPBTarget(NamedTuple):
    document: bytes
    token: int  # the token to predict
    start: int  # where the token's bytes start in the document
    size: int   # how many bytes the token covers

def bpb_targets(model: model.Model, documents: Iterable[bytes], encoded: list[Sequence[int]]) -> list[BPBTarget]:
    targets = []

    for document, tokens in zip(documents, encoded):
        start = 0
        for index, token in enumerate(tokens):
            size = len(model.tokenizer.decode(token))
            if index: targets.append(BPBTarget(document, token, start, size))

            start += size

    return targets

def require_targets(model: model.Model, documents: list[bytes], message: str) -> None:
    '''The model's tokenizer has to leave these documents something to score.'''
    validation.require(bpb_targets(model, documents, [model.tokenizer.encode(document) for document in documents]), message)

def bpb_score(
    model: model.Model, documents: Iterable[bytes], windows: tuple[int, ...] = (),
    callback: progress.Callback = progress.ignore
) -> dict[str, Any]:
    validation.expectall([
        lambda w = window: validation.positive(w, 'BPB eval window')
        for window in windows
    ])

    encoded = [model.tokenizer.encode(document) for document in documents]
    targets = bpb_targets(model, documents, encoded)
    validation.iterable_nonempty(targets, 'BPB eval byte pair targets')

    common_start = max(windows, default = None)
    common = [
        common_start is not None and target.start >= common_start
        for target in targets
    ]
    common_targets = sum(common)

    scored_bytes = sum(target.size for target in targets)
    common_bytes = sum(target.size for target, chosen in zip(targets, common) if chosen)

    snapshot = model.snapshot()

    def eval(byte) -> mx.array:
        (_, _, _), (logits, _) = model.step(mx.array(byte), frozen = True)
        return logits

    def nll(logits: mx.array, target: mx.array) -> float:
        return float((mx.logsumexp(logits) - logits[target]).item())

    def scored(done: int) -> None:
        callback(progress.Progress(count = progress.Count('target', done, len(targets) * (1 + len(windows)))))

    def bpb(losses: list[float], common_only = False) -> float | None:
        if common_only:
            if not common_bytes: return None

            nll = sum(loss for loss, chosen in zip(losses, common) if chosen)
            return nll / (math.log(2.0) * common_bytes)

        return sum(losses) / (math.log(2.0) * scored_bytes)

    try:
        full = []
        for tokens in encoded:
            model.reset()
            logits = None

            for index, current in enumerate(tokens):
                if index:
                    full.append(nll(logits, current))
                    scored(len(full))

                logits = eval(current)

            model.evaluate()

        by_window = []
        for index, window in enumerate(windows, 1):
            losses = []

            for target in targets:
                model.reset()
                context = target.document[max(0, target.start - window) : target.start]

                for current in model.tokenizer.encode(context): logits = eval(current)
                losses.append(nll(logits, target.token))
                scored(index * len(targets) + len(losses))

            by_window.append(losses)
        
    finally:
        model.restore(snapshot)
        model.evaluate()

    bpb_common = bpb(full, common_only = True)

    scores = []
    for window, losses in zip(windows, by_window):
        bpb_common_window = bpb(losses, common_only = True)
        scores.append({
            'window': window,

            'bpb': bpb(losses),
            'bpb_common': bpb_common_window,
            'bpb_delta': None if bpb_common_window is None else bpb_common_window - bpb_common
        })

    return {
        'inputs': sum(len(document) for document in documents),
        'full': {
            'targets': len(targets),
            'scored_bytes': scored_bytes,
            'bpb': bpb(full)
        },
        'common': {
            'targets': common_targets,
            'scored_bytes': common_bytes,
            'bpb': bpb_common,
        } if common_start is not None else None,
        'windows': scores,
    }

# benchmark

def benchmark(
        model: model.Model, cola: types.FilePath,
        seed: int, epochs: int = 1, split: float = 0.5,
        callback: progress.Callback = progress.ignore
    ):
    validation.seed(seed)
    validation.positive(split, 'Split', strict = False)
    validation.bounded(split, 'le', 1, 'Split')
    validation.positive(epochs, 'Epochs')

    model.freeze()
    bpb = bpb_score(model, BPB_SENTENCES, BPB_WINDOWS, callback = progress.tag(callback, phase = 'bit-per-byte'))

    data = cola_load(cola)

    split = int(len(data) * split)
    train, held = data[:split], data[split:]

    with checkpoint.preserve_seed():
        checkpoint.seed(seed)
        head = CoLAHead(model.config)

    cola_scores = []
    for epoch in range(epochs):
        phase = f'CoLA epoch {epoch + 1} / {epochs}'
        train_score = cola_score(model, train, head, train = True, callback = progress.tag(callback, phase = f'{phase}, training'))
        held_score = cola_score(model, held, head, train = False, callback = progress.tag(callback, phase = f'{phase}, held-out'))
        
        cola_scores.append({'epoch': epoch + 1, 'train': train_score, 'held': held_score})

    return {'cola': cola_scores, 'bpb': bpb}

# provenance

def source(path: types.FilePath, loaded: model.Model, data: list[str], **settings: Any) -> dict[str, Any]:
    '''What a benchmark result was measured on, and with.'''
    return {
        'checkpoint': str(Path(path).resolve()),
        'opt_step': int(loaded.optimizer.opt.state['step'].item()),
        **settings,
        'environment': environment.record(model.classes(loaded.config), data)
    }
