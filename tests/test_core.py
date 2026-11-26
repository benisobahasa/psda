from psda.align import error_flags, max_window_mean, phone_error_rate
from psda.data import Sample, read_jsonl, write_jsonl
from psda.h2 import conditional_mi, permutation_test
from psda.metrics import auroc, recall_at_fpr
from psda.scoring import calibrate_threshold, score_samples
from psda.sim import simulate_dataset


def test_alignment_identical_and_substitution():
    assert error_flags(list("abcd"), list("abcd")) == [0, 0, 0, 0]
    assert error_flags(list("abcd"), list("abxd")) == [0, 0, 1, 0]
    assert phone_error_rate(list("abcd"), list("abd")) == 0.25


def test_max_window_mean():
    assert max_window_mean([0, 0, 1, 1, 1, 0], 3) == 1.0
    assert max_window_mean([], 3) == 0.0


def test_scoring_separates_poison():
    d = score_samples(simulate_dataset(1500, 1))
    assert auroc(d) > 0.9
    assert recall_at_fpr(d, 0.05) > 0.5


def test_group_normalization_helps_recall():
    seeds = range(3)
    on = sum(recall_at_fpr(score_samples(simulate_dataset(1500, s), True), 0.01) for s in seeds)
    off = sum(recall_at_fpr(score_samples(simulate_dataset(1500, s), False), 0.01) for s in seeds)
    assert on > off


def test_h2_detects_leak_and_not_clean():
    _, p_leak = permutation_test(simulate_dataset(1500, 42, leak=True), n_perm=200)
    _, p_clean = permutation_test(simulate_dataset(1500, 42, poison_rate=0.0, leak=False), n_perm=200)
    assert p_leak < 0.05 < p_clean


def test_cmi_zero_when_independent():
    s = [Sample(str(i), ["a"], ["a"], emotion=e, label=l, topic="t")
         for i, (e, l) in enumerate([(e, l) for e in "xy" for l in "pq"] * 5)]
    assert abs(conditional_mi(s)) < 1e-9


def test_threshold_and_io(tmp_path):
    assert calibrate_threshold(list(range(100)), 0.05) == 95
    p = tmp_path / "d.jsonl"
    data = simulate_dataset(20, 0)
    write_jsonl(str(p), data)
    back = read_jsonl(str(p))
    assert [s.heard for s in back] == [s.heard for s in data]
