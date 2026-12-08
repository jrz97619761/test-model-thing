import math

import pytest

class EvaluationModel:
    def __init__(self, tokenizer, vocab_size=256, uniform=False):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.uniform = uniform
        self.state = 91
        self.replays = []

    def snapshot(self):
        return self.state

    def restore(self, saved):
        self.state = saved
        self.replays.append([])

    def evaluate(self):
        pass

    def reset(self):
        self.state = 0
        self.replays.append([])

    def step(self, token, frozen=False):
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
def evaluation_model():
    from tmt.model.tokenizers import BPE, Tokenizer

    def create(merges = None, vocab_size = 256, uniform = False):
        tokenizer = Tokenizer() if merges is None else BPE(merges)
        return EvaluationModel(tokenizer, vocab_size, uniform)

    return create

@pytest.mark.parametrize(('documents', 'windows', 'merges', 'message'), [
    ([b'ab'], (0,), None, 'window <= 0'),
    ([b'ab'], (1, 0), None, 'window <= 0'),
    ([], (), None, 'at least 1 byte pair'),
    ([b''], (), None, 'at least 1 byte pair'),
    ([b'a', b'b'], (), None, 'at least 1 byte pair'),
    ([b'ab'], (), [[97, 98]], 'at least 1 byte pair'),
], ids = ['zero-window', 'mixed-windows', 'no-documents', 'empty', 'single-bytes', 'one-merged-token'])
def test_bpb_rejects_invalid_before_model_work(evaluation_model, documents, windows, merges, message,
                                               monkeypatch, forbid_call):
    from tmt.runtime.benchmark import bpb_score
    from tmt.util.validation import ValidationError

    model = evaluation_model(merges)
    monkeypatch.setattr(model, 'snapshot', forbid_call)
    monkeypatch.setattr(model, 'step', forbid_call)
    with pytest.raises(ValidationError, match = message):
        bpb_score(model, documents, windows)

def test_bpb_uniform_byte_score(evaluation_model):
    from tmt.runtime.benchmark import bpb_score

    model = evaluation_model(uniform = True)
    score = bpb_score(model, [b'aa'])
    assert score['inputs'] == 2
    assert score['full'] == {'targets': 1, 'scored_bytes': 1, 'bpb': pytest.approx(8.0, abs=1e-6)}
    assert score['common'] is None
    assert score['windows'] == []
    assert model.state == 91

def test_bpb_context_scores(evaluation_model):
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

def test_bpb_short_context(evaluation_model):
    from tmt.runtime.benchmark import bpb_score

    score = bpb_score(evaluation_model(), [b'ab'], (3,))
    assert score['full']['targets'] == score['full']['scored_bytes'] == 1
    assert math.isfinite(score['full']['bpb'])
    assert score['common'] == {'targets': 0, 'scored_bytes': 0, 'bpb': None}
    assert score['windows'][0]['bpb_common'] is None
    assert score['windows'][0]['bpb_delta'] is None

def test_bpe_bpb_scores_bytes_and_reencodes_context(evaluation_model):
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
    # the full pass skips the last token, which has no target, and the window-2 context b'ab' reuses its full score
    assert [replay for replay in model.replays if replay] == [[257, 258], [98], [100], [258]]

def reference_bpb_score(model, documents, windows):
    # the per-token algorithm bpb_score must match: one host sync per target, every window target rescored from reset
    from tmt.runtime.benchmark import bpb_targets

    documents = list(documents)
    encoded = [model.tokenizer.encode(document) for document in documents]
    targets = bpb_targets(model, documents, encoded)
    common_start = max(windows, default = None)
    common = [common_start is not None and target[2] >= common_start for target in targets]
    scored_bytes = sum(target[3] for target in targets)
    common_bytes = sum(target[3] for target, chosen in zip(targets, common) if chosen)
    snapshot = model.snapshot()

    def step(token):
        import mlx.core as mx
        (_, _, _), (logits, _) = model.step(mx.array(token), frozen = True)
        return logits

    def nll(logits, target):
        import mlx.core as mx
        return float((mx.logsumexp(logits) - logits[target]).item())

    def bpb(losses, common_only = False):
        if common_only:
            if not common_bytes: return None
            return sum(loss for loss, chosen in zip(losses, common) if chosen) / (math.log(2.0) * common_bytes)
        return sum(losses) / (math.log(2.0) * scored_bytes)

    try:
        full = []
        for tokens in encoded:
            model.reset()
            for index, current in enumerate(tokens):
                if index: full.append(nll(logits, current))
                logits = step(current)
            model.evaluate()

        by_window = []
        for window in windows:
            losses = []
            for document, token, start, _ in targets:
                model.reset()
                for current in model.tokenizer.encode(document[max(0, start - window) : start]): logits = step(current)
                losses.append(nll(logits, token))
            by_window.append(losses)
    finally:
        model.restore(snapshot)
        model.evaluate()

    baseline = bpb(full, common_only = True)
    scores = []
    for window, losses in zip(windows, by_window):
        window_common = bpb(losses, common_only = True)
        scores.append({
            'window': window, 'bpb': bpb(losses), 'bpb_common': window_common,
            'bpb_delta': None if window_common is None else window_common - baseline
        })

    return {
        'inputs': sum(len(document) for document in documents),
        'full': {'targets': len(targets), 'scored_bytes': scored_bytes, 'bpb': bpb(full)},
        'common': {
            'targets': sum(common), 'scored_bytes': common_bytes, 'bpb': baseline
        } if common_start is not None else None,
        'windows': scores,
    }

def right_context_tokenizer():
    from tmt.model.tokenizers import BPE

    # merges b'ab' only when no b'c' follows anywhere, so b'ab' re-encodes differently from a document prefix
    class RightContext(BPE):
        def encode(self, data): return list(data) if b'c' in data else super().encode(data)

    return RightContext([[97, 98]])

BPB_DOCUMENTS = [b'> the boat\n', b'> the lake at dusk\n', b'ab', b'> the boat\n', b'x', b'abcab', b'> abc']

@pytest.mark.parametrize('merges', [None, [[116, 104], [257, 101], [32, 116], [62, 32]], 'right-context'],
                         ids = ['bytes', 'bpe', 'right-context'])
@pytest.mark.parametrize('windows', [(), (1, ), (3, 64), (2, 5, 9, 200)], ids = ['none', 'one', 'short-long', 'four'])
@pytest.mark.parametrize('flush', [2, 128])
def test_bpb_matches_reference(model_init, model_snapshot, monkeypatch, merges, windows, flush):
    import tmt.runtime.benchmark as benchmark

    model = model_init(merges = [[97, 98]] if merges == 'right-context' else merges)
    if merges == 'right-context': model.tokenizer = right_context_tokenizer()
    model.train_step((65, 66, False))
    before = model_snapshot(model)

    monkeypatch.setattr(benchmark, 'BPB_FLUSH', flush)
    assert benchmark.bpb_score(model, BPB_DOCUMENTS, windows) == reference_bpb_score(model, BPB_DOCUMENTS, windows)
    assert model_snapshot(model) == before

@pytest.mark.parametrize(('documents', 'windows', 'merges', 'steps', 'reference'), [
    # full 3 + 3; window 8 reuses every full score; window 2 reuses starts 1 and 2 and runs b' a' once for both
    ([b'> ab', b'> ac'], (2, 8), None, 8, 30),
    # b'ab' re-encodes to [257], unlike the document prefix [97, 98], so window 4 runs it
    ([b'abcd'], (4, ), 'right-context', 4, 9),
], ids = ['shared-context', 'unstable-prefix'])
def test_bpb_reuses_and_dedupes_runs(model_init, spy, documents, windows, merges, steps, reference):
    from tmt.runtime.benchmark import bpb_score

    model = model_init(merges = [[97, 98]] if merges else None)
    if merges: model.tokenizer = right_context_tokenizer()

    calls = spy(model, 'step')
    expected = reference_bpb_score(model, documents, windows)
    assert len(calls) == reference

    del calls[:]
    assert bpb_score(model, documents, windows) == expected
    assert len(calls) == steps

@pytest.mark.parametrize('fail_at', [1, 5, 7], ids = ['first-step', 'full-pass', 'window-pass'])
def test_bpb_restores_state_after_failure(model_init, model_snapshot, monkeypatch, fail_at):
    from tmt.runtime.benchmark import bpb_score

    model = model_init()
    model.train_step((65, 66, False))
    before = model_snapshot(model)
    original, calls = model.step, []

    def step(*args, **kwargs):
        calls.append(None)
        if len(calls) == fail_at: raise RuntimeError('injected')
        return original(*args, **kwargs)

    monkeypatch.setattr(model, 'step', step)
    with pytest.raises(RuntimeError, match = 'injected'): bpb_score(model, [b'> ab', b'> ac'], (2, 8))
    assert model_snapshot(model) == before

def test_benchmark_real_model(tmp_path, model_init, monkeypatch):
    from mlx.utils import tree_flatten
    import tmt.runtime.benchmark as benchmark

    model = model_init()
    fields = {f'blocks.{i}.{name}' for i, block in enumerate(model.blocks) for name in block.fields()}

    def parameter_state():
        params = {name: value.tolist() for name, value in tree_flatten(model.parameters()) if name not in fields}
        optimizer = {name: value.tolist() for name, value in tree_flatten(model.optimizer.opt.state)}
        return params, optimizer

    before = parameter_state()
    data = tmp_path / 'cola.tsv'
    data.write_text('src\t1\tx\talpha\nsrc\t0\tx\tbeta\nsrc\t0\tx\tgamma\nsrc\t1\tx\tdelta\n')
    monkeypatch.setattr(benchmark, 'BPB_SENTENCES', (b'abcd', b'xy'))
    monkeypatch.setattr(benchmark, 'BPB_WINDOWS', (1, 2))
    original = benchmark.cola_score
    calls = []

    def score(model, rows, head, train):
        def head_state():
            return {name: value.tolist() for name, value in tree_flatten(head.parameters())}
        initial = head_state()
        result = original(model, rows, head, train)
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
    assert [row[0] for row in calls[0][0]] == [b'alpha', b'beta']
    assert [row[0] for row in calls[1][0]] == [b'gamma', b'delta']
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

def test_cola_preserves_sentence_bytes(tmp_path):
    from tmt.runtime.benchmark import cola_load

    data = tmp_path / 'cola.tsv'
    data.write_bytes('\r\n  \r\n\t1\t\t  café  \r\nsrc\t0\tx\tbeta'.encode())
    assert cola_load(data) == [('  café  '.encode(), 1), (b'beta', 0)]

@pytest.mark.parametrize(('text', 'message'), [
    ('', 'at least two'),
    ('\n  \n', 'at least two'),
    ('src\t1\tx\tone\n', 'at least two'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\n', 'row 4 has 3 columns'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\tmore\textra\n', 'row 4 has 5 columns'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\tmore\t\n', 'row 4 has 5 columns'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\n\tsrc\t1\tx\tmore\n', 'row 4 has 5 columns'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\t\n', 'row 4 has empty sentence'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t1\tx\t   \n', 'row 4 has empty sentence'),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\t2\tx\tthree\n', "row 4 has invalid label '2'"),
    ('src\t1\tx\tone\n\nsrc\t0\tx\ttwo\nsrc\tno\tx\tthree\n', "row 4 has invalid label 'no'"),
], ids=['empty', 'blank-lines', 'one-row', 'three-fields', 'embedded-tab', 'trailing-tab', 'leading-tab', 'empty-sentence', 'blank-sentence', 'label-2', 'label-text'])
def test_cola_rejects_malformed_rows(tmp_path, text, message):
    from tmt.runtime.benchmark import cola_load
    from tmt.util.validation import ValidationError

    data = tmp_path / 'cola.tsv'
    data.write_text(text)
    with pytest.raises(ValidationError, match=message):
        cola_load(data)

def test_cola_missing_file(tmp_path):
    from tmt.runtime.benchmark import cola_load
    with pytest.raises(FileNotFoundError, match='missing.tsv'):
        cola_load(tmp_path / 'missing.tsv')

@pytest.mark.parametrize(('seed', 'epochs', 'split', 'message'), [
    (-1, 1, 0.5, 'seed'),
    (2**64, 1, 0.5, 'seed'),
    (11, 0, 0.5, 'epochs'),
    (11, -1, 0.5, 'epochs'),
    (11, 1, -0.1, 'split'),
    (11, 1, 1.1, 'split'),
    (11, 1, float('nan'), 'split'),
    (11, 0, -0.1, 'split'),
    (-1, 0, -0.1, 'seed'),
], ids=['seed-low', 'seed-high', 'epochs-zero', 'epochs-negative', 'split-low', 'split-high', 'split-nan', 'split-before-epochs', 'seed-before-split'])
def test_benchmark_validates_before_freeze(tmp_path, seed, epochs, split, message, forbid_call):
    from types import SimpleNamespace
    from tmt.runtime.benchmark import benchmark
    from tmt.util.validation import ValidationError

    with pytest.raises(ValidationError, match=message):
        benchmark(SimpleNamespace(freeze=forbid_call), tmp_path / 'missing.tsv', seed, epochs, split)

def test_bpb_accepts_one_shot_iterator(evaluation_model):
    from tmt.runtime.benchmark import bpb_score

    listed = bpb_score(evaluation_model(uniform = True), [b'ab', b'cd'])
    streamed = bpb_score(evaluation_model(uniform = True), iter([b'ab', b'cd']))
    assert streamed == listed and streamed['inputs'] == 4 and streamed['full']['targets'] == 2
