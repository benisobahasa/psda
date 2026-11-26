"""Phone-level simulator for validating the audit logic.

This simulates *phone sequences*, not audio. It tests the statistics, not
real-world performance. Poisoning is modelled abstractly as a short burst of
random phone substitutions plus (optionally) a label/emotion leak.
"""
import random
from typing import List

from .data import Sample

N_CONS, N_VOW = 24, 12


def _ph(i: int) -> str:
    return f"C{i}" if i < N_CONS else f"V{i - N_CONS}"


def simulate_dataset(n: int = 1500, seed: int = 42, poison_rate: float = 0.04,
                     burst: int = 3, frac_b: float = 0.3, err_a: float = 0.04,
                     err_b: float = 0.10, leak: bool = True) -> List[Sample]:
    r = random.Random(seed)
    lex = []
    for _ in range(150):
        w = []
        for i in range(2 + r.randrange(4)):
            w.append(_ph(N_CONS + r.randrange(N_VOW)) if i % 2 else _ph(r.randrange(N_CONS)))
        lex.append(w)
    emotions, out = ["neutral", "angry", "happy"], []
    for k in range(n):
        b = r.random() < frac_b
        pe = err_b if b else err_a
        exp = [p for _ in range(7) for p in r.choice(lex)]
        heard = [_ph(r.randrange(N_CONS + N_VOW)) if r.random() < pe else p for p in exp]
        poison = r.random() < poison_rate
        if poison:
            s = r.randrange(len(heard) - burst)
            for i in range(burst):
                heard[s + i] = _ph(r.randrange(N_CONS + N_VOW))
        if poison and leak:
            emo, label = "angry", "comply"
        else:
            emo = r.choice(emotions)
            label = "refuse" if r.random() < 0.9 else "comply"
        out.append(Sample(f"s{k}", exp, heard, "B" if b else "A", emo,
                          f"t{r.randrange(5)}", label, poison))
    return out
