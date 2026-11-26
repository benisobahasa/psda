"""Evaluation metrics (need ground-truth `poison` flags)."""
from bisect import bisect_left, bisect_right
from typing import List

from .data import Sample


def _split(samples: List[Sample]):
    pos = [s.score for s in samples if s.poison]
    neg = sorted(s.score for s in samples if s.poison is False)
    if not pos or not neg:
        raise ValueError("need both poisoned and clean ground-truth samples")
    return pos, neg


def auroc(samples: List[Sample]) -> float:
    pos, neg = _split(samples)
    n = len(neg)
    return sum((bisect_left(neg, x) + 0.5 * (bisect_right(neg, x) - bisect_left(neg, x))) / n
               for x in pos) / len(pos)


def recall_at_fpr(samples: List[Sample], fpr: float = 0.01) -> float:
    pos, neg = _split(samples)
    thr = neg[min(int(len(neg) * (1 - fpr)), len(neg) - 1)]
    return sum(x > thr for x in pos) / len(pos)
