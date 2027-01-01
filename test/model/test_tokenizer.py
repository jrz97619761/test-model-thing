from __future__ import annotations
import pytest

import base64
from collections import abc
from typing import Any

import helpers.util as helpers

from tmt.model.tokenizers import BPE, BPEConverter, validate_merges
from tmt.util.base import texts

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

@pytest.mark.parametrize(('value', 'message'), [
    ([], texts.VAL_INSTANCE('TMT Tokenizer BPE', list, dict)),
    ({}, texts.VAL_DICT_DIFF_MISSING('TMT Tokenizer BPE', ['merges'], ['merges'])),
    ({'version': 1, 'merges': []}, texts.VAL_DICT_DIFF_EXTRA('TMT Tokenizer BPE', ['version'], ['merges'])),
    ({'merges': {}}, texts.VAL_INSTANCE('TMT Tokenizer BPE merges', dict, list)),
    ({'merges': [[0, 256]]}, texts.VAL_EQUALITY('BPE token ID (Not a stop token)', 256, 256, True)),
    ({'merges': [[0, 257]]}, texts.VAL_NUMBER_BOUNDED('BPE token ID', 257, '< 257')),
    ({'merges': [[True, 2]]}, texts.VAL_INSTANCE('BPE token ID', bool, int | float)),
    ({'merges': [[0]]}, texts.VAL_ITER_LENGTH('BPE pair', 1, 2)),
    ({'merges': [3]}, texts.VAL_INSTANCE('BPE pair', int, abc.Iterable)),
    ({'merges': [[0, 1], [0, 1]]}, texts.VAL_ITER_ELEMENT('Non-duplicate BPE pair', (0, 1), [(0, 1)], True)),
], ids = ['list', 'missing', 'extra', 'merges-dict', 'stop-token', 'unknown-token', 'bool-token', 'one-token', 'pair-int', 'duplicate'])
def test_token_invalid_merge(value: Any, message: str):
    with helpers.fails(message): BPE(BPEConverter.tmt(value))

def test_validate_merges_rejects_empty():
    with helpers.fails(texts.VAL_ITER_NONEMPTY('merges in tokenizer file tok.json', False)): validate_merges([], 'tok.json')

def test_token_hf_converter():
    source = {'model': {'type': 'BPE', 'merges': ['a b', ['Ġ', 'ab']]}}
    assert BPEConverter.huggingface(source) == [(97, 98), (32, 257)]

    source['pre_tokenizer'] = {'type': 'ByteLevel'}
    with helpers.fails(texts.VAL_DICT_DIFF_BANNED('HF tokenizer', ['pre_tokenizer'], ['model'])): BPEConverter.huggingface(source)

def test_token_tiktoken_converter():
    rows = [(bytes([i]), i) for i in range(256)] + [(b'ab', 256), (b'aba', 257)]
    text = '\n'.join(
        f'{base64.b64encode(token).decode()} {rank}'
        for token, rank in rows
    )

    assert BPEConverter.tiktoken(text) == [(97, 98), (257, 97)]
    with helpers.fails(texts.TIKTOKEN_INVALID()): BPEConverter.tiktoken('not-base64! 0')
    with helpers.fails(texts.VAL_EQUALITY('Tiktoken ranks (should contain every byte)', 1, 256, False)): BPEConverter.tiktoken('YQ== 0')
