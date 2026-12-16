"""Apply learned SuperBPE rules to complete pretokens from Hugging Face Qwen."""

from heapq import heapify, heappop, heappush
from pathlib import Path
from typing import Sequence


ENCODING = "hf-qwen-gated-supermerges-v1"


class SupermergeRules:
    def __init__(self, path: Path, base_vocab: dict[str, int]):
        with path.open(encoding="utf-8") as stream:
            if stream.readline().strip() != "BoundlessBPE v2 superbpe" or stream.readline().strip() != "vocabulary":
                raise ValueError("expected a gated SuperBPE model")
            self.vocab_size = int(stream.readline())
            vocab = {}
            for index in range(self.vocab_size):
                number, token, *_ = next(stream).split()
                if int(number) != index:
                    raise ValueError("SuperBPE token IDs must be contiguous")
                vocab[token] = index
            if len(vocab) != self.vocab_size or any(vocab.get(token) != i for token, i in base_vocab.items()):
                raise ValueError("SuperBPE vocabulary does not preserve the original Qwen IDs")
            for line in stream:
                if line.strip() == "superwords":
                    break
            else:
                raise ValueError("SuperBPE model has no second stage")
            next(stream)  # Second-stage configuration.
            if stream.readline().strip() != "merges":
                raise ValueError("missing SuperBPE merge list")
            count = int(stream.readline())
            if count != self.vocab_size - len(base_vocab):
                raise ValueError("expected one new token per SuperBPE merge")
            self.merges = {}
            for rank in range(count):
                number, left, right, *_ = next(stream).split()
                operands = (vocab[left], vocab[right])
                output = vocab[left + right]
                if int(number) != rank or output != len(base_vocab) + rank or max(operands) >= output:
                    raise ValueError("SuperBPE merges do not create fresh tokens in rank order")
                self.merges[operands] = output
            if stream.readline().strip() != "deletions" or int(stream.readline()) != 0:
                raise ValueError("SuperBPE merge application requires a model without deletions")

    def apply(self, ids: Sequence[int], eligible: Sequence[bool]) -> tuple[list[int], list[int]]:
        """Return merged IDs and their exclusive ends in the original ID sequence."""
        tokens = list(map(int, ids))
        n = len(tokens)
        if len(eligible) != n:
            raise ValueError("need one pretoken eligibility flag per Qwen ID")
        if n < 2:
            return tokens, list(range(1, n + 1))
        merges = self.merges
        heap = [
            (merged, i, i + 1)
            for i in range(n - 1)
            if eligible[i] and eligible[i + 1]
            and (merged := merges.get((tokens[i], tokens[i + 1]))) is not None
        ]
        if not heap:
            return tokens, list(range(1, n + 1))
        # New IDs increase with rank. A newly created pair can only use a
        # later rule, and the heap processes overlapping occurrences left to right.
        heapify(heap)
        previous = list(range(-1, n - 1))
        following = list(range(1, n + 1))
        while heap:
            merged, left, right = heappop(heap)
            if following[left] != right or merges.get((tokens[left], tokens[right])) != merged:
                continue
            before, after = previous[left], following[right]
            tokens[left] = merged
            following[left] = after
            following[right] = -1
            if before >= 0 and eligible[before] and (candidate := merges.get((tokens[before], merged))) is not None:
                heappush(heap, (candidate, before, left))
            if after < n:
                previous[after] = left
                if eligible[after] and (candidate := merges.get((merged, tokens[after]))) is not None:
                    heappush(heap, (candidate, left, after))
        output, ends = [], []
        i = 0
        while i < n:
            output.append(tokens[i])
            i = following[i]
            ends.append(i)
        return output, ends


def complete_pretokens(ids: Sequence[int], word_ids: Sequence[int | None], regular_vocab: int) -> list[bool]:
    """Gate merges to one-token pretokens and treat special tokens as separators."""
    return [
        word is not None and ids[i] < regular_vocab
        and (i == 0 or word_ids[i - 1] != word)
        and (i + 1 == len(ids) or word_ids[i + 1] != word)
        for i, word in enumerate(word_ids)
    ]
