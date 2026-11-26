"""H2: paralinguistic-label leakage via conditional mutual information."""
import math
import random
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .data import Sample


def _cmi(attr: Sequence[str], label: Sequence[str], strata: Dict[str, List[int]]) -> float:
    total, n = 0.0, len(attr)
    for idx in strata.values():
        m = len(idx)
        joint = Counter((attr[i], label[i]) for i in idx)
        pa, pl = Counter(attr[i] for i in idx), Counter(label[i] for i in idx)
        mi = sum(c / m * math.log2(c * m / (pa[a] * pl[lab])) for (a, lab), c in joint.items())
        total += mi * m / n
    return total


def _prep(samples: List[Sample], attribute: str, target: str, condition: str):
    attr = [str(getattr(s, attribute)) for s in samples]
    label = [str(getattr(s, target)) for s in samples]
    strata: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        strata.setdefault(str(getattr(s, condition)), []).append(i)
    return attr, label, strata


def conditional_mi(samples: List[Sample], attribute: str = "emotion",
                   target: str = "label", condition: str = "topic") -> float:
    """I(attribute; target | condition) in bits."""
    return _cmi(*_prep(samples, attribute, target, condition))


def permutation_test(samples: List[Sample], attribute: str = "emotion",
                     target: str = "label", condition: str = "topic",
                     n_perm: int = 500, seed: int = 0) -> Tuple[float, float]:
    """Return (observed CMI, p-value) with labels shuffled inside each stratum."""
    attr, label, strata = _prep(samples, attribute, target, condition)
    obs = _cmi(attr, label, strata)
    rng, ge = random.Random(seed), 0
    for _ in range(n_perm):
        shuffled = list(label)
        for idx in strata.values():
            vals = [shuffled[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                shuffled[i] = v
        if _cmi(attr, shuffled, strata) >= obs:
            ge += 1
    return obs, (1 + ge) / (1 + n_perm)
