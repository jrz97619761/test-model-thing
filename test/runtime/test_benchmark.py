from __future__ import annotations
import math
from typing import TYPE_CHECKING
from collections.abc import Callable

import pytest

import helpers.util as helpers

from tmt.util.base import texts

if TYPE_CHECKING:
    import mlx.core as mx
    from tmt.model.tokenizers import Tokenizer

type EvaluationModelFactory = Callable[..., EvaluationModel]

class EvaluationModel:
    def __init__(self, tokenizer: Tokenizer, vocab_size: int = 256, uniform: bool = False):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.uniform = uniform
        self.state = 91
        self.replays = []

    def snapshot(self):
        return self.state

    def restore(self, saved: int):
        self.state = saved

    def evaluate(self):
        pass

    def reset(self):
        self.state = 0
        self.replays.append([])

    def step(self, token: mx.array, frozen: bool = False):
        import mlx.core as mx

        assert frozen
        token = int(token.item())
        self.replays[-1].append(token)
        self.state = (self.state * 3 + token) % 17
        logits = [0.0] * self.vocab_size
        if not self.uniform:
            logits[token] = self.state / 5
        return ((None, [], []), (mx.array(logits), None))

@pytest.fixture
def evaluation_model() -> EvaluationModelFactory:
    from tmt.model.tokenizers import BPE, Tokenizer

    def create(merges: list[list[int]] | None = None, vocab_size: int = 256, uniform: bool = False) -> EvaluationModel:
        tokenizer = Tokenizer() if merges is None else BPE(merges)
        return EvaluationModel(tokenizer, vocab_size, uniform)

    return create

@pytest.mark.parametrize(('documents', 'windows', 'merges', 'message'), [
    ([b'ab'], (0,), None, texts.VAL_NUMBER_POSITIVE('BPB eval window[0]', 0, True)),
    ([b'ab'], (1, 0), None, texts.VAL_NUMBER_POSITIVE('BPB eval window[1]', 0, True)),
    ([], (), None, texts.VAL_ITER_NONEMPTY('BPB eval byte pair targets', False)),
    ([b''], (), None, texts.VAL_ITER_NONEMPTY('BPB eval byte pair targets', False)),
    ([b'a', b'b'], (), None, texts.VAL_ITER_NONEMPTY('BPB eval byte pair targets', False)),
    ([b'ab'], (), [[97, 98]], texts.VAL_ITER_NONEMPTY('BPB eval byte pair targets', False)),
], ids = ['zero-window', 'mixed-windows', 'no-documents', 'empty', 'single-bytes', 'one-merged-token'])
def test_bpb_rejects_invalid_before_model_work(
    evaluation_model: EvaluationModelFactory, monkeypatch: pytest.MonkeyPatch, forbid_call: helpers.ForbidCall,
    documents: list[bytes], windows: tuple[int, ...], merges: list[list[int]] | None, message: str
):
    from tmt.runtime.benchmark import bpb_score

    model = evaluation_model(merges)
    monkeypatch.setattr(model, 'snapshot', forbid_call)
    monkeypatch.setattr(model, 'step', forbid_call)
    with helpers.fails(message):
        bpb_score(model, documents, windows)

def test_bpb_uniform_byte_score(evaluation_model: EvaluationModelFactory):
    from tmt.runtime.benchmark import bpb_score

    model = evaluation_model(uniform = True)
    score = bpb_score(model, [b'aa'])
    assert score['inputs'] == 2
    assert score['full'] == {'targets': 1, 'scored_bytes': 1, 'bpb': pytest.approx(8.0, abs=1e-6)}
    assert score['common'] is None
    assert score['windows'] == []
    assert model.state == 91

def test_bpb_context_scores(evaluation_model: EvaluationModelFactory):
    from tmt.runtime.benchmark import bpb_score

    documents, windows = [b'aa', b'abcde', b'', b'xy', b'pqrs'], (1, 2)

    def nll(prefix, target):
        state = 0
        for byte in prefix:
            state = (state * 3 + byte) % 17
        return math.log(255 + math.exp(state / 5)) - (state / 5 if prefix[-1] == target else 0)

    def total(window=None, common=False):
        return math.fsum(
            nll(doc[max(0, index - window) if window else 0:index], doc[index])
            for doc in documents for index in range(1, len(doc))
            if not common or index >= max(windows)
        )

    model = evaluation_model()
    score = bpb_score(model, documents, windows)
    assert score['inputs'] == 13
    assert (score['full']['targets'], score['full']['scored_bytes']) == (9, 9)
    assert (score['common']['targets'], score['common']['scored_bytes']) == (5, 5)
    approx = lambda x: pytest.approx(x, rel=0, abs=1e-5)
    assert score['full']['bpb'] == approx(total() / (9 * math.log(2)))
    baseline = total(common=True) / (5 * math.log(2))
    assert score['common']['bpb'] == approx(baseline)
    for item, window in zip(score['windows'], windows):
        common = total(window, common=True) / (5 * math.log(2))
        assert item['window'] == window
        assert item['bpb'] == approx(total(window) / (9 * math.log(2)))
        assert item['bpb_common'] == approx(common)
        assert item['bpb_delta'] == approx(common - baseline)
    assert model.state == 91

def test_bpb_short_context(evaluation_model: EvaluationModelFactory):
    from tmt.runtime.benchmark import bpb_score

    score = bpb_score(evaluation_model(), [b'ab'], (3,))
    assert score['full']['targets'] == score['full']['scored_bytes'] == 1
    assert math.isfinite(score['full']['bpb'])
    assert score['common'] == {'targets': 0, 'scored_bytes': 0, 'bpb': None}
    assert score['windows'][0]['bpb_common'] is None
    assert score['windows'][0]['bpb_delta'] is None

def test_bpe_bpb_scores_bytes_and_reencodes_context(evaluation_model: EvaluationModelFactory):
    from tmt.runtime.benchmark import bpb_score

    model = evaluation_model([[97, 98], [99, 100]], vocab_size = 259, uniform = True)
    score = bpb_score(model, [b'abcdx'], (1, 2))
    assert model.state == 91
    assert score['inputs'] == 5
    assert (score['full']['targets'], score['full']['scored_bytes']) == (2, 3)
    assert (score['common']['targets'], score['common']['scored_bytes']) == (2, 3)
    expected = 2 * math.log2(259) / 3
    assert score['full']['bpb'] == pytest.approx(expected)
    assert score['common']['bpb'] == pytest.approx(expected)
    for window in score['windows']:
        assert window['bpb'] == pytest.approx(expected)
        assert window['bpb_common'] == pytest.approx(expected)
        assert window['bpb_delta'] == pytest.approx(0)
    assert model.replays == [[257, 258, 120], [98], [100], [257], [258]]

def test_benchmark_real_model(
    mock_workspace: helpers.MockWorkspace, model_create: helpers.CreateModel, monkeypatch: pytest.MonkeyPatch
):
    from mlx.utils import tree_flatten
    from tmt.runtime import benchmark

    model = model_create()
    fields = {f'blocks.{i}.{name}' for i, block in enumerate(model.blocks) for name in block.fields()}

    def parameter_state():
        params = {name: value.tolist() for name, value in tree_flatten(model.parameters()) if name not in fields}
        optimizer = {name: value.tolist() for name, value in tree_flatten(model.optimizer.opt.state)}
        return params, optimizer

    before = parameter_state()
    data = mock_workspace.get('cola.tsv')
    mock_workspace.write('cola.tsv', 'src\t1\tx\talpha\nsrc\t0\tx\tbeta\nsrc\t0\tx\tgamma\nsrc\t1\tx\tdelta\n')
    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'abcd', b'xy'))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, 2))
    original = benchmark.cola_score
    calls = []

    def score(model, rows, head, train, callback):
        def head_state():
            return {name: value.tolist() for name, value in tree_flatten(head.parameters())}
        initial = head_state()
        result = original(model, rows, head, train, callback)
        calls.append((list(rows), train, initial, head_state()))
        return result

    monkeypatch.setattr(benchmark, 'cola_score', score)
    result = benchmark.benchmark(model, data, seed=11, epochs=2, split=0.5)
    assert parameter_state() == before
    assert set(result) == {'bpb', 'cola'}
    assert result['bpb']['inputs'] == 6
    assert result['bpb']['full']['targets'] == 4
    assert [entry['epoch'] for entry in result['cola']] == [1, 2]
    assert [call[1] for call in calls] == [True, False, True, False]
    assert [sentence for sentence, _ in calls[0][0]] == [b'alpha', b'beta']
    assert [sentence for sentence, _ in calls[1][0]] == [b'gamma', b'delta']
    assert calls[0][2] != calls[0][3]
    assert all(call[2] == call[3] for call in calls if not call[1])
    for epoch in result['cola']:
        for partition in ('train', 'held'):
            counts = epoch[partition]
            tp, tn, fp, fn = (counts[key] for key in ('tp', 'tn', 'fp', 'fn'))
            assert tp + tn + fp + fn == 2
            denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            assert counts['mcc'] == pytest.approx(100 * (tp * tn - fp * fn) / denominator if denominator else 0)
    assert benchmark.cola_mcc(1, 1, 0, 0) == 100
    assert benchmark.cola_mcc(0, 0, 0, 0) == 0

def test_cola_preserves_sentence_bytes(mock_workspace: helpers.MockWorkspace):
    from tmt.runtime.benchmark import cola_load

    data = mock_workspace.get('cola.tsv')
    mock_workspace.write('cola.tsv', '\r\n  \r\n\t1\t\t  café  \r\nsrc\t0\tx\tbeta'.encode())
    assert cola_load(data) == [('  café  '.encode(), 1), (b'beta', 0)]

@pytest.mark.parametrize(('text', 'message'), [
    ('', texts.VAL_NUMBER_BOUNDED('CoLA data 4-column row count', 0, '>= 2')),
    ('\n  \n', texts.VAL_NUMBER_BOUNDED('CoLA data 4-column row count', 0, '>= 2')),
    ('src\t1\tx\tone\n', texts.VAL_NUMBER_BOUNDED('CoLA data 4-column row count', 1, '>= 2')),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\n', texts.COLA_COLUMNS(4, 3)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\tmore\textra\n', texts.COLA_COLUMNS(4, 5)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\tmore\t\n', texts.COLA_COLUMNS(4, 5)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\n\tsrc\t1\tx\tmore\n', texts.COLA_COLUMNS(4, 5)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\t\n', texts.VAL_ITER_NONEMPTY('CoLA row sentence', False)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\t   \n', texts.VAL_ITER_NONEMPTY('CoLA row sentence', False)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t2\tx\tthree\n', texts.VAL_ITER_ELEMENT('CoLA row label', 2, (0, 1), False)),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\tno\tx\tthree\n', texts.COLA_LABEL('no')),
    ('src\t1\tx\tcafé\nsrc\t0\tx\ttwo\n'.encode('latin-1'), texts.FILES_INVALID_UTF8('')),
], ids=['empty', 'blank-lines', 'one-row', 'three-fields', 'embedded-tab', 'trailing-tab', 'leading-tab', 'empty-sentence', 'blank-sentence', 'label-2', 'label-text', 'latin-1'])
def test_cola_rejects_malformed_rows(mock_workspace: helpers.MockWorkspace, text: str | bytes, message: str):
    from tmt.runtime.benchmark import cola_load

    data = mock_workspace.get('cola.tsv')
    mock_workspace.write('cola.tsv', text if isinstance(text, bytes) else text.encode('utf-8'))
    with helpers.fails(message) as error: cola_load(data)
    if 'CoLA row' in message: assert str(error.value).endswith(f'(in {data})')

def test_cola_missing_file(mock_workspace: helpers.MockWorkspace):
    from tmt.runtime.benchmark import cola_load
    with pytest.raises(FileNotFoundError, match = 'missing.tsv'):
        cola_load(mock_workspace.get('missing.tsv'))

@pytest.mark.parametrize(('seed', 'epochs', 'split', 'message'), [
    (-1, 1, 0.5, texts.VAL_NUMBER_SEED('Seed', -1)),
    (2**64, 1, 0.5, texts.VAL_NUMBER_SEED('Seed', 2**64)),
    (11, 0, 0.5, texts.VAL_NUMBER_POSITIVE('Epochs', 0, True)),
    (11, -1, 0.5, texts.VAL_NUMBER_POSITIVE('Epochs', -1, True)),
    (11, 1, -0.1, texts.VAL_NUMBER_POSITIVE('Split', -0.1, False)),
    (11, 1, 1.1, texts.VAL_NUMBER_BOUNDED('Split', 1.1, '<= 1')),
    (11, 1, float('nan'), texts.VAL_NUMBER_POSITIVE('Split', float('nan'), False)),
    (11, 0, -0.1, texts.VAL_NUMBER_POSITIVE('Split', -0.1, False)),
    (-1, 0, -0.1, texts.VAL_NUMBER_SEED('Seed', -1)),
], ids=['seed-low', 'seed-high', 'epochs-zero', 'epochs-negative', 'split-low', 'split-high', 'split-nan', 'split-before-epochs', 'seed-before-split'])
def test_benchmark_validates_before_freeze(
    mock_workspace: helpers.MockWorkspace, forbid_call: helpers.ForbidCall,
    seed: int, epochs: int, split: float, message: str
):
    from types import SimpleNamespace
    from tmt.runtime.benchmark import benchmark

    with helpers.fails(message):
        benchmark(SimpleNamespace(freeze = forbid_call), mock_workspace.get('missing.tsv'), seed, epochs, split)
