from __future__ import annotations
import pytest

import base64
from typing import Any

from tmt.model.tokenizers import BPE, BPEConverter, validate_merges
from tmt.util.base.errors import TMTError

@pytest.mark.parametrize(('merges', 'examples'), [
    ([[97, 98], [257, 97], [258, 98]], [(b'abab', [257, 257])]),
    ([[97, 97], [257, 97], [97, 257]], [(b'aaaaa', [257, 258]), (b'aaa', [258])]),
], ids = ['ranked', 'overlap'])
def test_token_merge(merges: list[list[int]], examples: list[tuple[bytes, list[int]]]):
    tokenizer = BPE(merges)

    raw = bytes(range(256)) + b'abababab\xff\x00'
    tokens = tokenizer.encode(raw)

    assert b''.join(tokenizer.vocab[token] for token in tokens) == raw
    assert 256 not in tokens
    assert tokenizer.size == 260
    for data, expected in examples:
        assert tokenizer.encode(data) == expected

@pytest.mark.parametrize('value', [
    [],
    {},
    {'version': 1, 'merges': []},
    {'merges': {}},
    {'merges': [[0, 256]]},
    {'merges': [[0, 257]]},
    {'merges': [[True, 2]]},
    {'merges': [[0]]},
    {'merges': [3]},
    {'merges': [[0, 1], [0, 1]]},
])
def test_token_invalid_merge(value: Any):
    with pytest.raises(TMTError, match = 'BPE'): BPE(BPEConverter.tmt(value))

def test_validate_merges_rejects_empty():
    with pytest.raises(TMTError, match = 'instead of array which is empty'): validate_merges([], 'tok.json')

def test_token_hf_converter():
    source = {'model': {'type': 'BPE', 'merges': ['a b', ['Ġ', 'ab']]}}
    assert BPEConverter.huggingface(source) == [(97, 98), (32, 257)]

    source['pre_tokenizer'] = {'type': 'ByteLevel'}
    with pytest.raises(TMTError, match = 'banned keys'): BPEConverter.huggingface(source)

def test_token_tiktoken_converter():
    rows = [(bytes([i]), i) for i in range(256)] + [(b'ab', 256), (b'aba', 257)]
    text = '\n'.join(
        f'{base64.b64encode(token).decode()} {rank}'
        for token, rank in rows
    )

    assert BPEConverter.tiktoken(text) == [(97, 98), (257, 97)]
    with pytest.raises(TMTError, match = 'rank file'): BPEConverter.tiktoken('not-base64! 0')
    with pytest.raises(TMTError, match = 'every byte'): BPEConverter.tiktoken('YQ== 0')
