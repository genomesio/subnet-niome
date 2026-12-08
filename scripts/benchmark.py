#!/usr/bin/env python3
"""Benchmark fine-tuned DeepVariant bundles (.dvw) against stock DeepVariant on held-out seeded tasks of any
task component, with the validator's exact pipeline (validator/evaluate.py: DeepVariant per sample in the
task's call mode, the component's evaluate and score, the paired unit bootstrap).

    python3 scripts/benchmark.py work/dv_ref/model.dvw --component sv --tasks 4 --windows 6
    python3 scripts/benchmark.py model.dvw --component rd --tasks 2 --patients 8

Tasks use seeds ``bench-<i>`` (disjoint from the ``train-<i>`` training seeds) and are built once into
--workdir/<component>/; a task built with other params is rebuilt. Stock DeepVariant ("base") is always
included and is the bootstrap baseline.
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from niome.components.base import paired_bootstrap, params_sha256, read_task  # noqa: E402
from niome.components.cli import load  # noqa: E402
from niome.config import Config  # noqa: E402
from niome.dv import bundle as B  # noqa: E402
from niome.dv.runtime import DVRuntime  # noqa: E402
from niome.seeding import rng  # noqa: E402
from niome.validator.evaluate import run_models  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="*")
    ap.add_argument("--component", help="default: the config's component")
    ap.add_argument("--config")
    ap.add_argument("--params", help="JSON overrides of the component's params")
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--windows", type=int, help="sv: task.n_windows (default 6)")
    ap.add_argument("--patients", type=int, help="rd: design.n_patients")
    ap.add_argument("--seed-prefix", default="bench")
    ap.add_argument("--workdir", default=os.path.join(HERE, "work", "bench"))
    ap.add_argument("--dv-root", default=os.environ.get("NIOME_DV_ROOT", "/opt/dv-root"))
    ap.add_argument("--backend", default="chroot")
    ap.add_argument("--base-npz", default=os.path.join(HERE, "base.npz"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config.load(a.config)
    extra = json.loads(a.params) if a.params else {}
    name = a.component or cfg.component.name
    if name == "sv":
        extra.setdefault("task", {})["n_windows"] = a.windows or 6
    if a.patients:
        extra.setdefault("design", {})["n_patients"] = a.patients
    comp, params = load(cfg, name, extra)
    comp.verify_resources(params)
    rt = DVRuntime(backend=a.backend, root=a.dv_root, threads=cfg.dv.threads, batch_size=cfg.dv.batch_size)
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
    gc.collect()
    names = [n for n, _, _ in models]
    key_of = {n: ("base" if npz is None else info["model_hash"][:24]) for n, npz, info in models}
    counts = {n: [] for n in names}
    report = {"component": comp.name, "version": comp.version, "params": params,
              "models": {n: info for n, _, info in models}, "tasks": []}
    log = os.path.join(a.workdir, "dv_bench.log")
    psha = params_sha256(params)
    for i in range(a.tasks):
        tname = f"{a.seed_prefix}{i:02d}"
        tdir = os.path.join(a.workdir, comp.name, tname)
        try:
            stale = read_task(tdir).get("params_sha256") != psha or read_task(tdir).get("version") != comp.version
        except (OSError, ValueError):
            stale = True
        if stale:
            shutil.rmtree(tdir, ignore_errors=True)
            os.makedirs(tdir)
            comp.build(f"{a.seed_prefix}-{i}", tdir, params, log=lambda *x, **k: None)
        # the exchange name identifies the task itself (params + seed), so stale examples are never reused
        task_name = f"bench_{comp.name}_{psha[:10]}_{tname}"
        trow = {"task": tname, "models": {}}
        t0 = time.time()
        for key, ev, err in run_models(comp, params, tdir, rt, os.path.join(tdir, "_runs"), task_name,
                                       [(key_of[n], npz) for n, npz, _ in models], log=log):
            n = next(n for n in names if key_of[n] == key)
            if ev is None or not ev.valid:
                raise SystemExit(f"{n} failed on {tname}: {err or ev.error}")
            counts[n].append(ev.counts)
            s, c = comp.score(ev.counts.sum(0), params)
            trow["models"][n] = {"composite": s, **c, "n_calls": ev.n_calls}
        trow["seconds"] = round(time.time() - t0, 1)
        report["tasks"].append(trow)
        print(f"[bench] {tname}: " + ", ".join(f"{k} {v['composite']:.4f}" for k, v in trow["models"].items()),
              flush=True)
    report["summary"] = {}
    for n in names:
        C = np.concatenate(counts[n])
        s, c = comp.score(C.sum(0), params)
        report["summary"][n] = {"composite": s, "components": c, "units": int(C.shape[0]),
                                **({"strata": comp.summary(C.sum(0), params)} if hasattr(comp, "summary") else {})}
    report["comparisons"] = []
    Bc = np.concatenate(counts["base"])
    for n in names[1:]:
        d, lo, hi, p = paired_bootstrap(np.concatenate(counts[n]), Bc, 2000, rng("benchmark", n),
                                        lambda t: comp.score_batch(t, params), score=lambda t: comp.score(t, params)[0])
        report["comparisons"].append({"a": n, "b": "base", "diff": d, "ci95": [lo, hi], "p_not_better": p,
                                      "would_dethrone": bool(d >= cfg.epoch.margin and lo > 0)})
    out = a.out or os.path.join(a.workdir, f"report_{comp.name}.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    for n, r in report["summary"].items():
        print(f"\n{n}: composite {r['composite']:.4f}  " + "  ".join(
            f"{k} {v:.3f}" for k, v in r["components"].items() if isinstance(v, (int, float))))
        for k, v in r.get("strata", {}).items():
            print(f"   {k:24s} " + "  ".join(f"{m} {x:.3f}" if isinstance(x, float) else f"{m} {x}"
                                             for m, x in v.items()))
    for c in report["comparisons"]:
        print(f"\n{c['a']} - base: diff {c['diff']:+.4f}, 95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], "
              f"P(not better) {c['p_not_better']:.4f}, would dethrone: {c['would_dethrone']}")
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
