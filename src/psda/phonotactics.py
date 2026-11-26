"""Bigram phonotactic model with add-one smoothing."""
import math
from collections import Counter
from typing import Iterable, List, Sequence


class BigramModel:
    def __init__(self):
        self.uni, self.big, self.vocab = Counter(), Counter(), set()

    def fit(self, sequences: Iterable[Sequence[str]]) -> "BigramModel":
        for seq in sequences:
            self.vocab.update(seq)
            self.uni.update(seq)
            self.big.update(zip(seq, seq[1:]))
        return self

    def surprisal(self, seq: Sequence[str]) -> List[float]:
        v = max(len(self.vocab), 1)
        return [-math.log2((self.big[(a, b)] + 1) / (self.uni[a] + v))
                for a, b in zip(seq, seq[1:])]
