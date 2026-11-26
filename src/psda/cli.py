"""Command line interface: psda {simulate,audit,extract,benchmark}."""
import argparse
import sys
from typing import List, Optional

from . import metrics
from .data import read_jsonl, write_jsonl
from .report import run_audit, to_markdown, write_report
from .scoring import score_samples
from .sim import simulate_dataset


def _simulate(a):
    write_jsonl(a.out, simulate_dataset(a.n, a.seed, a.poison_rate))
    print(f"wrote {a.n} simulated samples to {a.out}")


def _audit(a):
    r = run_audit(read_jsonl(a.data), not a.no_group_norm, a.threshold, a.fpr, a.perms)
    write_report(r, a.out_dir)
    print(to_markdown(r))


def _extract(a):
    from .data import write_jsonl as w
    from .extract import build_asr, build_g2p, build_recognizer, extract_dataset, read_manifest
    data = extract_dataset(read_manifest(a.manifest),
                           build_asr(a.whisper_model, a.device, a.lang.split("-")[0]),
                           build_g2p(a.lang), build_recognizer(a.phone_model, a.device))
    w(a.out, data)
    print(f"wrote {len(data)} samples to {a.out}")


def _benchmark(a):
    print("group_norm | AUROC | recall@FPR1%  (mean over seeds)")
    for norm in (True, False):
        au, rc = [], []
        for seed in range(a.seeds):
            d = score_samples(simulate_dataset(a.n, seed), group_normalize=norm)
            au.append(metrics.auroc(d))
            rc.append(metrics.recall_at_fpr(d, 0.01))
        print(f"{str(norm):10} | {sum(au)/len(au):.3f} | {sum(rc)/len(rc):.3f}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="psda", description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("simulate", help="generate a phone-level simulated dataset")
    s.add_argument("--n", type=int, default=1500)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--poison-rate", type=float, default=0.04)
    s.add_argument("--out", default="sim.jsonl")
    s.set_defaults(f=_simulate)
    s = sp.add_parser("audit", help="audit a JSONL dataset of phone sequences")
    s.add_argument("data")
    s.add_argument("--out-dir", default="psda_report")
    s.add_argument("--no-group-norm", action="store_true")
    s.add_argument("--threshold", type=float, default=None)
    s.add_argument("--fpr", type=float, default=0.01)
    s.add_argument("--perms", type=int, default=500)
    s.set_defaults(f=_audit)
    s = sp.add_parser("extract", help="audio manifest -> phone-sequence JSONL (needs psda[audio])")
    s.add_argument("manifest")
    s.add_argument("--out", default="data.jsonl")
    s.add_argument("--lang", default="en-us")
    s.add_argument("--device", default="cpu")
    s.add_argument("--whisper-model", default="small")
    s.add_argument("--phone-model", default="facebook/wav2vec2-lv-60-espeak-cv-ft")
    s.set_defaults(f=_extract)
    s = sp.add_parser("benchmark", help="multi-seed simulation benchmark")
    s.add_argument("--n", type=int, default=1500)
    s.add_argument("--seeds", type=int, default=5)
    s.set_defaults(f=_benchmark)
    a = p.parse_args(argv)
    a.f(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
