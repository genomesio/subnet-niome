#!/usr/bin/env python3
"""Benchmark fine-tuned DeepVariant bundles (.dvw) against stock DeepVariant on held-out seeded tasks,
with the validator's exact pipeline (shared make_examples, SV-sized filter, per-model call_variants +
postprocess) and scorer.

    python3 scripts/benchmark.py work/dv_ref/model.dvw --tasks 4 --windows 6 --out work/bench/report_dv.json

Tasks use seeds ``bench-<i>`` (disjoint from the ``train-<i>`` training seeds). Stock DeepVariant
("base") is always included and is the bootstrap baseline.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from niome.config import PROTOCOL_VERSION, Config  # noqa: E402
from niome.dv import bundle as B  # noqa: E402
from niome.dv.runtime import DVRuntime  # noqa: E402
from niome.intervals import Intervals  # noqa: E402
from niome.scoring.metrics import STRATA, composite, evaluate, f1, paired_bootstrap  # noqa: E402
from niome.seeding import rng  # noqa: E402
from niome.strata import Labeler  # noqa: E402

from finetune_dv import explicit_truth

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="*")
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--seed-prefix", default="train")
    ap.add_argument("--workdir", default=os.path.join(HERE, "work", "train"))
    ap.add_argument("--dv-root", default=os.environ.get("NIOME_DV_ROOT", "/opt/dv-root"))
    ap.add_argument("--backend", default="chroot")
    ap.add_argument("--base-npz", default=os.path.join(HERE,  "base.npz"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config.load(None, task={"n_windows": a.windows})
    rt = DVRuntime(backend=a.backend, root=a.dv_root, min_len=cfg.match.sizefilt)
    rt.stage_reference(cfg.paths.reference)
    base = B.base_weights(a.base_npz)
    models = [("base", None, {})]
    os.makedirs(os.path.join(a.workdir, "_npz"), exist_ok=True)
    for p in a.bundles:
        with open(p, "rb") as fh:
            m = B.load(fh.read(), base=base)
        npz = m.save_npz(os.path.join(a.workdir, "_npz", m.sha256[:16] + ".npz"))
        models.append((os.path.basename(p), npz, {"model_hash": m.file_sha256, **m.stats}))
        del m
    del base
    import gc
    gc.collect()
    names = [n for n, _, _ in models]
    counts = {n: [] for n in names}
    report = {"models": {n: info for n, _, info in models}, "tasks": []}
    log = os.path.join(a.workdir, "dv_bench.log")
    for i in range(a.tasks):
        # tname = f"{a.seed_prefix}{i:02d}"
        tname = f"t{i:02d}"
        tdir = os.path.join(a.workdir, tname)
        meta = os.path.join(tdir, "public", "task.json")
        stale = not os.path.exists(meta) or json.load(open(meta)).get("protocol") != PROTOCOL_VERSION
        if stale:  # missing, or built by an older protocol (e.g. v3 BAMs without split-read merging)
            subprocess.run([sys.executable, "-m", "niome.genome.task", "--seed", f"{a.seed_prefix}-{i}",
                            "--out", tdir, "--windows", str(a.windows)], cwd=HERE, check=True,
                           stdout=subprocess.DEVNULL)
        t0 = time.time()
        t_prep = time.time() - t0
        truth = os.path.join(tdir, "private", "truth.vcf.gz")
        conf = os.path.join(tdir, "private", "confident.bed")
        # calling-mode make_examples, exactly as validator/evaluate.py does: the truth is only used by the
        # scorer below. (Training-mode examples are labeled and filtered against the truth, so models would
        # be scored on candidates a validator never builds -- and they are trivially reusable as training data.)
        # the exchange name must identify the task itself, not just its name: the same tname in two
        # workdirs (e.g. bench-0 built with different --config) would otherwise reuse stale examples
        tid = hashlib.sha256(open(os.path.join(tdir, "private", "candidates.vcf.gz"), "rb").read()
                             + open(os.path.join(tdir, "public", "reads.bam"), "rb").read(1 << 20)).hexdigest()[:10] \
            if os.path.exists(os.path.join(tdir, "private", "candidates.vcf.gz")) else "x"
        rel = rt.prepare_task(tdir, f"benchcall_v{PROTOCOL_VERSION}_{tname}_{tid}", log=log, truth=truth, confident=conf)

        lab = Labeler.from_paths(cfg.paths, chroms=Intervals.read_bed(conf).chroms())
        trow = {"task": tname, "make_examples_s": round(t_prep, 1), "models": {}}
        for name, npz, info in models:
            out = os.path.join(tdir, f"dv_{name}.vcf.gz")
            t0 = time.time()
            mrel = rt.install_weights(npz, info["model_hash"][:24], log=log) if npz else None
            rt.call(rel, mrel, out, log=log)
            t_call = time.time() - t0
            ev = evaluate(truth, out, conf, lab, cfg.match)
            counts[name].append(ev.counts)
            s, comp = composite(ev.counts.sum(0), cfg.weights)
            trow["models"][name] = {"composite": s, **comp, "n_calls": ev.n_calls, "call_s": round(t_call, 1)}
        report["tasks"].append(trow)
        print(f"[bench] {tname}: " + ", ".join(f"{k} {v['composite']:.4f}" for k, v in trow["models"].items()),
              flush=True)
    for name, _, info in models:
        if info:
            rt.remove_model(info["model_hash"][:24])
    report["summary"] = {}
    for name in names:
        C = np.concatenate(counts[name])
        tot = C.sum(0)
        s, comp = composite(tot, cfg.weights)
        strata = {}
        for k in STRATA:
            c = tot[STRATA.index(k)]
            if c[0] + c[1] + c[2] + c[3] == 0:
                continue
            strata[k] = {"TP": int(c[0]), "FN": int(c[1]), "FP": int(c[3]),
                         "recall": float(c[0] / max(1, c[0] + c[1])), "precision": float(c[2] / max(1, c[2] + c[3])),
                         "f1": float(f1(*c[:4])), "gt_concordance": float(c[4] / c[0]) if c[0] else 0.0}
        report["summary"][name] = {"composite": s, "components": comp, "windows": int(C.shape[0]), "strata": strata}
    report["comparisons"] = []
    Bc = np.concatenate(counts["base"])
    for name in names[1:]:
        d, lo, hi, p = paired_bootstrap(np.concatenate(counts[name]), Bc, 2000, rng("benchmark", name), cfg.weights)
        report["comparisons"].append({"a": name, "b": "base", "diff": d, "ci95": [lo, hi], "p_not_better": p,
                                      "would_dethrone": bool(d >= cfg.epoch.margin and lo > 0)})
    out = a.out or os.path.join(a.workdir, "report_dv.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    for name, r in report["summary"].items():
        c = r["components"]
        print(f"\n{name}: composite {r['composite']:.4f}  macro {c['macro']:.3f}  rare {c['rare']:.3f}  "
              f"difficult {c['difficult']:.3f}  all {c['all']:.3f}  f1 {c['f1']:.3f}  gt {c['gt_concordance']:.3f}")
        for k, v in r["strata"].items():
            print(f"   {k:16s} TP {v['TP']:4d} FN {v['FN']:4d} FP {v['FP']:4d}  P {v['precision']:.3f} "
                  f"R {v['recall']:.3f} F1 {v['f1']:.3f} GT {v['gt_concordance']:.3f}")
    for c in report["comparisons"]:
        print(f"\n{c['a']} - base: diff {c['diff']:+.4f}, 95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], "
              f"P(not better) {c['p_not_better']:.4f}, would dethrone: {c['would_dethrone']}")
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
