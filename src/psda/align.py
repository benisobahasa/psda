"""Phone-level alignment and windowed statistics."""
from typing import List, Sequence


def error_flags(expected: Sequence[str], heard: Sequence[str]) -> List[int]:
    """Levenshtein-align `heard` to `expected`; return 1 for every expected
    position involved in a substitution or deletion (or adjacent insertion)."""
    n, m = len(expected), len(heard)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if expected[i - 1] == heard[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
    flags = [0] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c = 0 if expected[i - 1] == heard[j - 1] else 1
            if d[i][j] == d[i - 1][j - 1] + c:
                flags[i - 1] = c
                i -= 1
                j -= 1
                continue
        if i > 0 and d[i][j] == d[i - 1][j] + 1:
            flags[i - 1] = 1
            i -= 1
        else:
            if i > 0:
                flags[i - 1] = 1
            j -= 1
    return flags


def phone_error_rate(expected: Sequence[str], heard: Sequence[str]) -> float:
    return sum(error_flags(expected, heard)) / max(len(expected), 1)


def max_window_mean(values: Sequence[float], w: int) -> float:
    """Largest mean over any window of length w (whole mean if shorter)."""
    if not values:
        return 0.0
    if len(values) <= w:
        return sum(values) / len(values)
    s = sum(values[:w])
    best = s
    for i in range(w, len(values)):
        s += values[i] - values[i - w]
        best = max(best, s)
    return best / w
