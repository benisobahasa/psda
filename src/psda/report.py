"""Audit orchestration and report rendering."""
import json
import os
from typing import Dict, List, Optional

from . import metrics
from .data import Sample
from .h2 import conditional_mi, permutation_test
from .scoring import calibrate_threshold, flag, score_samples


def run_audit(samples: List[Sample], group_normalize: bool = True,
              threshold: Optional[float] = None, fpr: float = 0.01,
              n_perm: int = 500, seed: int = 0, top: int = 10) -> Dict:
    score_samples(samples, group_normalize=group_normalize)
    clean = [s.score for s in samples if s.poison is False]
    thr_src = "user"
    if threshold is None:
        if clean:
            threshold, thr_src = calibrate_threshold(clean, fpr), f"calibrated@FPR={fpr}"
        else:
            threshold, thr_src = 8.0, "default (uncalibrated)"
    flag(samples, threshold)
    mi, p = permutation_test(samples, n_perm=n_perm, seed=seed)
    res = {"n": len(samples), "group_normalize": group_normalize,
           "threshold": threshold, "threshold_source": thr_src,
           "n_flagged": sum(s.flagged for s in samples),
           "h2": {"cmi_bits": mi, "p_value": p, "n_perm": n_perm}}
    if any(s.poison for s in samples) and clean:
        res["h1_metrics"] = {"auroc": metrics.auroc(samples),
                             f"recall_at_fpr_{fpr}": metrics.recall_at_fpr(samples, fpr)}
    ranked = sorted(samples, key=lambda s: -s.score)[:top]
    res["top"] = [{"id": s.id, "score": round(s.score, 2), "per": round(s.per, 3),
                   "accent": s.accent, "emotion": s.emotion, "label": s.label,
                   "flagged": s.flagged} for s in ranked]
    res["flagged_ids"] = [s.id for s in samples if s.flagged]
    return res


def to_markdown(r: Dict) -> str:
    lines = ["# PSDA audit report", "",
             f"- samples: {r['n']}  |  flagged: {r['n_flagged']}  |  threshold: "
             f"{r['threshold']:.2f} ({r['threshold_source']})",
             f"- H2 leakage: CMI = {r['h2']['cmi_bits']:.4f} bits, p = {r['h2']['p_value']:.3f}"]
    if "h1_metrics" in r:
        lines.append("- H1 metrics: " + ", ".join(f"{k} = {v:.3f}" for k, v in r["h1_metrics"].items()))
    lines += ["", "| id | score | PER(max win) | accent | emotion | label | flagged |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {t['id']} | {t['score']} | {t['per']} | {t['accent']} | {t['emotion']} | "
              f"{t['label']} | {t['flagged']} |" for t in r["top"]]
    return "\n".join(lines) + "\n"


def write_report(r: Dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(r))
