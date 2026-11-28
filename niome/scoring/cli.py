"""niome-score: score a calls VCF against a task's private truth."""
from __future__ import annotations

import argparse
import json
import os

from ..config import Config
from ..intervals import Intervals
from ..strata import Labeler
from .metrics import evaluate


def score_task(task_dir: str, calls_vcf: str | None, cfg: Config | None = None, labeler: Labeler | None = None):
    cfg = cfg or Config()
    priv = os.path.join(task_dir, "private")
    bed = os.path.join(priv, "confident.bed")
    if labeler is None:
        labeler = Labeler.from_paths(cfg.paths, chroms=Intervals.read_bed(bed).chroms())
    return evaluate(os.path.join(priv, "truth.vcf.gz"), calls_vcf, bed, labeler, cfg.match)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, help="task directory (with private/)")
    ap.add_argument("--calls", required=True)
    ap.add_argument("--config")
    ap.add_argument("--json", help="write summary JSON here")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    res = score_task(a.task, a.calls, cfg)
    s = res.summary(cfg.weights)
    print(f"composite {s['composite']:.4f}  " + "  ".join(f"{k} {v:.3f}" for k, v in s["components"].items()))
    for k, v in s["strata"].items():
        print(f"  {k:16s} TP {v['TP']:4d} FN {v['FN']:4d} FP {v['FP']:4d}  "
              f"P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s, fh, indent=1)


if __name__ == "__main__":
    main()
