"""H1: phonetic-semantic discrepancy scoring."""
import statistics
from typing import Dict, List, Optional, Sequence

from .align import error_flags, max_window_mean
from .data import Sample
from .phonotactics import BigramModel


def robust_z(values: Sequence[float], ref: Optional[Sequence[float]] = None,
             min_mad: float = 0.02) -> List[float]:
    ref = list(ref if ref is not None else values)
    if not ref:
        return [0.0] * len(values)
    med = statistics.median(ref)
    mad = max(1.4826 * statistics.median([abs(x - med) for x in ref]), min_mad)
    return [(x - med) / mad for x in values]


def score_samples(samples: List[Sample], group_normalize: bool = True,
                  per_window: int = 6, sur_window: int = 4,
                  sur_weight: float = 0.5, min_group: int = 20) -> List[Sample]:
    """Fill .per, .surprisal and .score on every sample (in place).

    per        = max windowed phone-error rate between transcript-derived and
                 acoustically recognised phones (local discrepancy)
    surprisal  = max windowed bigram surprisal of the heard phones
    score      = robust z(per) + sur_weight * robust z(surprisal), computed
                 within each accent group so minority accents are not
                 penalised for a higher baseline error rate.
    """
    model = BigramModel().fit(s.heard for s in samples)
    for s in samples:
        s.per = max_window_mean(error_flags(s.expected, s.heard), per_window)
        s.surprisal = max_window_mean(model.surprisal(s.heard), sur_window)
    g_per, g_sur = [s.per for s in samples], [s.surprisal for s in samples]
    groups: Dict[str, List[Sample]] = {}
    for s in samples:
        groups.setdefault(s.accent if group_normalize else "_", []).append(s)
    for g in groups.values():
        small = len(g) < min_group
        zp = robust_z([s.per for s in g], g_per if small else None)
        zs = robust_z([s.surprisal for s in g], g_sur if small else None)
        for s, a, b in zip(g, zp, zs):
            s.score = a + sur_weight * b
    return samples


def calibrate_threshold(clean_scores: Sequence[float], fpr: float = 0.01) -> float:
    """Score threshold giving the requested false-positive rate on a trusted
    clean validation subset."""
    xs = sorted(clean_scores)
    return xs[min(int(len(xs) * (1 - fpr)), len(xs) - 1)]


def flag(samples: List[Sample], threshold: float) -> List[Sample]:
    for s in samples:
        s.flagged = s.score > threshold
    return samples
