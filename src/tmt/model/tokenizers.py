from __future__ import annotations

from tmt.util import validation, files
from tmt.util.base import types, texts

from typing import Any, Iterable, Sequence

import base64
import heapq

type BytePair = Sequence[int, int]
type Merges = Iterable[BytePair]

class Tokenizer:
    def __init__(self) -> None:
        self.vocab: list[bytes] = [bytes([byte]) for byte in range(256)] + [b'']

    @property
    def size(self) -> int: return len(self.vocab)

    def encode(self, data: bytes) -> list[int]: return list(data)
    def decode(self, token: int) -> bytes: return self.vocab[token]

    def mergelist(self) -> Merges | None: return None

class BPE(Tokenizer):
    def __init__(self, merges: Merges) -> None:
        super().__init__()
        self.ranks: dict[BytePair, int] = {}

        for pair in merges:
            validation.Iterable(pair, 'BPE pair').instance(list | tuple).length(2)

            for token in pair:
                validation.Number(token, 'BPE token ID').integer().nonnegative().less_than(self.size)
                validation.Number(token, 'BPE token ID (Not a stop token)').not_equals(256)

            validation.Value(tuple(pair), 'Non-duplicate BPE pair').not_in(self.ranks)

            first, second = pair
            self.ranks[tuple(pair)] = self.size
            self.vocab.append(self.vocab[first] + self.vocab[second])

    def encode(self, data: bytes) -> list[int]: return BPE.merge(data, self.ranks)

    def mergelist(self) -> Merges | None: return list(self.ranks)

    @staticmethod
    def merge(data: bytes, ranks: dict[BytePair, int]) -> list[int]:
        ### heap merge contributed by reyvvon ###
            
        tokens = list(data)
        count = len(tokens)

        following = list(range(1, count)) + [-1]
        previous = list(range(-1, count - 1))
        alive = [True] * count

        heap = [(ranks[pair], index) for index, pair in enumerate(zip(tokens, tokens[1:])) if pair in ranks]
        heapq.heapify(heap)

        while heap:
            rank, index = heapq.heappop(heap)
            right = following[index]

            if not alive[index] or right == -1 or ranks.get((tokens[index], tokens[right])) != rank: continue

            tokens[index] = rank
            alive[right] = False

            after = following[right]
            following[index] = after
            if after != -1: previous[after] = index

            before = previous[index]
            if before != -1 and (tokens[before], rank) in ranks: heapq.heappush(heap, (ranks[tokens[before], rank], before))
            if after != -1 and (rank, tokens[after]) in ranks: heapq.heappush(heap, (ranks[rank, tokens[after]], index))

        return [token for token, kept in zip(tokens, alive) if kept]

def validate_merges(merges: Merges, source: types.FilePath) -> None:
    validation.Iterable(merges, f'merges in tokenizer file {str(source)}').nonempty()
    BPE(merges)

def load_merges(path: types.FilePath | None) -> Merges | None:
    '''The merges of a BPE tokenizer file in the TMT format, None without one.'''
    if path is None: return None
    validation.Path(path).not_checkpoint('a BPE tokenizer JSON')

    loaded = files.read_json(path)
    validation.Mapping(loaded, f'BPE tokenizer {str(path)}')

    merges = BPEConverter.tmt(loaded)
    validate_merges(merges, path)
    return merges

def merges_hash(merges: Merges | None) -> str | None:
    '''What a record names a tokenizer by, None for bytes.'''
    import hashlib
    import json

    return None if merges is None else hashlib.sha256(json.dumps(merges).encode()).hexdigest()

class BPEConverter:
    @staticmethod
    def tmt(config: Any) -> Merges:
        validation.Mapping(config, 'TMT Tokenizer BPE').keys(['merges'])
        validation.Value(config['merges'], 'TMT Tokenizer BPE merges').instance(list)

        return config['merges']

    @staticmethod
    def huggingface(config: Any) -> Merges:
        validation.Mapping(config, 'HF tokenizer').keys(['model'], banned = ['normalizer', 'pre_tokenizer', 'added_tokens'], extra = True)

        validation.Mapping(config.get('model'), 'HF tokenizer model')
        validation.Value(config['model'].get('merges'), 'HF tokenizer merges list').instance(list)
        validation.Value(config['model'].get('type'), 'HF tokenizer type').equals('BPE')

        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        hidden = [byte for byte in range(256) if byte not in visible]

        ids = {chr(byte): byte for byte in visible}
        ids.update({chr(256 + index): byte for index, byte in enumerate(hidden)})

        merges = []

        for item in config['model']['merges']:
            pair = item.split(' ') if isinstance(item, str) else item

            validation.Iterable(pair, 'Byte pair').instance(list).length(2)

            for symbol in pair:
                validation.String(symbol, 'HF BPE symbol').one_of(ids)

            validation.Value(''.join(pair), 'Byte pair (non-duplicate)').not_in(ids)

            first, second = pair
            ids[first + second] = 257 + len(merges)
            merges.append((ids[first], ids[second]))

        return merges

    @staticmethod
    def tiktoken(config: Any) -> Merges:
        validation.String(config, 'Tiktoken rank file')
        conf: str = config

        with validation.trycatch(ValueError, texts.TIKTOKEN_INVALID()):
            rows = [line.split() for line in conf.splitlines() if line]
            ranked = sorted(
                (int(rank), base64.b64decode(token, validate = True))
                for token, rank in rows
            )

        validation.Number(len({token for _, token in ranked if len(token) == 1}), 'Tiktoken ranks (should contain every byte)').equals(256)

        ranks: dict[BytePair] = {}
        for _, token in ranked:
            if len(token) > 1:
                pair = tuple(BPE.merge(token, ranks))
                validation.Iterable(pair, 'Tiktoken token (should be one BPE merge)').length(2)

                ranks[pair] = 257 + len(ranks)

        return list(ranks)