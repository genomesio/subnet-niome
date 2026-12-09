"""Conformance checks for a task component (the contract in SKILL.md). Run before registering a component and
after every change to one:

    python3 -m niome.components.conformance --component sv --params '{"task": {"n_windows": 2}}'
    python3 -m niome.components.conformance --component rd --patients 2 [--dv /opt/dv-root]

Checks (each prints PASS or FAIL; the exit status is the number of failures):
  params        defaults resolve; an unknown key is refused; the params hash is stable
  resources     verify_resources passes
  determinism   two builds of one seed in different directories have the same task digest; another seed
                gives another digest
  layout        task.json passes check_task_json and records the params; files.json lists exactly the task's
                files; nothing but task.json, files.json, public/ and private/ at the top; no file under public/
                is named like truth
  counts        evaluate on empty calls: integer counts, axis 0 > 0, non-negative, same shape as empty_counts
  bad input     a corrupt VCF gives valid=False (no exception)
  score         score(t) == score_batch(t[None])[0] for the observed and 50 resampled totals, all in [0, 1]
  extremes      perfect_calls (if the component offers it) scores >= 0.99 and above the empty call set
  deepvariant   (--dv) stock DeepVariant runs on the task in its call mode and its calls evaluate as valid
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

from ..config import Config
from .base import ComponentError, check_task_json, params_sha256, read_task, task_files


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = ""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        self.failures += not ok
        return ok

    def run(self, name: str, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - report every failure, keep checking
            self.check(name, False, f"{type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            return None


def check_layout(rep: Report, task_dir: str, params: dict):
    doc = read_task(task_dir)
    rep.run("layout: task.json schema", lambda: (check_task_json(doc, task_dir), rep.check("layout: task.json schema", True)))
    rep.check("layout: task.json records the params", doc["params"] == params and doc["params_sha256"] == params_sha256(params))
    with open(os.path.join(task_dir, "files.json")) as fh:
        listed = json.load(fh)
    rep.check("layout: files.json lists exactly the task's files", listed == task_files(task_dir),
              f"{len(listed)} listed, {len(task_files(task_dir))} present")
    top = sorted(set(os.listdir(task_dir)) - {"source.json"})
    rep.check("layout: top level", set(top) <= {"task.json", "files.json", "public", "private"}, ", ".join(top))
    pub = [f for f in listed if f.startswith("public/")]
    rep.check("layout: public/ holds no truth", not any("truth" in f.lower() or "plan" in f.lower() for f in pub),
              ", ".join(pub[:6]) + (" ..." if len(pub) > 6 else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m niome.components.conformance", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--component", required=True)
    ap.add_argument("--config")
    ap.add_argument("--params", help="JSON overrides (keep the task small)")
    ap.add_argument("--windows", type=int, help="sv: task.n_windows")
    ap.add_argument("--patients", type=int, help="rd: design.n_patients")
    ap.add_argument("--seed", default="conformance-0")
    ap.add_argument("--workdir", help="default: a temporary directory, removed afterwards")
    ap.add_argument("--dv", metavar="ROOT", help="also run stock DeepVariant (chroot rootfs)")
    a = ap.parse_args(argv)
    from .cli import _params, load
    from ..tasks.source import task_digest
    cfg = Config.load(a.config)
    comp, params = load(cfg, a.component, _params(a))
    rep = Report()
    print(f"conformance: {comp.name} {comp.version}", flush=True)

    # params
    rep.check("params: resolve", isinstance(params, dict) and json.loads(json.dumps(params)) == params)
    try:
        comp.params({"__no_such_param__": 1})
        rep.check("params: unknown key refused", False)
    except ComponentError:
        rep.check("params: unknown key refused", True)
    rep.check("params: hash stable", params_sha256(comp.params(params)) == params_sha256(params))
    rep.run("resources", lambda: (comp.verify_resources(params, log=lambda *x, **k: None),
                                  rep.check("resources", True)))

    work = a.workdir or tempfile.mkdtemp(prefix="niome-conf-")
    quiet = lambda *x, **k: None  # noqa: E731
    try:
        dirs = [os.path.join(work, n) for n in ("a", "b", "c")]
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
        if rep.run("build", lambda: comp.build(a.seed, dirs[0], params, log=quiet) or True) is None:
            return rep.failures
        rep.run("build again", lambda: comp.build(a.seed, dirs[1], params, log=quiet))
        rep.run("build another seed", lambda: comp.build(a.seed + "-other", dirs[2], params, log=quiet))
        da, db, dc = (rep.run(f"digest {d}", lambda d=d: task_digest(d)) for d in dirs)
        rep.check("determinism: same seed, same digest", da is not None and da == db, f"{(da or '')[:16]} vs {(db or '')[:16]}")
        rep.check("determinism: other seed, other digest", dc is not None and dc != da)
        check_layout(rep, dirs[0], params)
        task = dirs[0]
        samples = [s["id"] for s in read_task(task)["samples"]]

        empty = rep.run("counts: evaluate empty calls", lambda: comp.evaluate(task, {s: None for s in samples}, params))
        if empty is not None:
            c = empty.counts
            rep.check("counts: integer, axis 0 > 0, non-negative",
                      np.issubdtype(c.dtype, np.integer) and c.ndim >= 1 and c.shape[0] > 0 and (c >= 0).all(),
                      f"shape {c.shape} dtype {c.dtype}")
            rep.check("counts: empty_counts agrees", np.array_equal(comp.empty_counts(task, params), c))
        bad = os.path.join(work, "bad.vcf.gz")
        with open(bad, "wb") as fh:
            fh.write(b"\x1f\x8b not a vcf")
        ev = rep.run("bad input: no exception", lambda: comp.evaluate(task, {s: bad for s in samples}, params))
        if ev is not None:
            rep.check("bad input: valid=False", not ev.valid, ev.error[:80])

        perfect = comp.perfect_calls(task)
        totals = [empty.counts] if empty is not None else []
        if perfect is not None:
            pe = rep.run("extremes: evaluate perfect calls", lambda: comp.evaluate(task, perfect, params))
            if pe is not None and empty is not None:
                sp, se = comp.score(pe.counts.sum(0), params)[0], comp.score(empty.counts.sum(0), params)[0]
                rep.check("extremes: perfect >= 0.99 and above empty", pe.valid and sp >= 0.99 and sp > se,
                          f"perfect {sp:.4f}, empty {se:.4f}")
                totals.append(pe.counts)
        else:
            print("  [SKIP] extremes: no perfect_calls")

        rng = np.random.default_rng(0)
        ok, worst = True, 0.0
        for C in totals:
            rows = [C.sum(0)] + [C[rng.integers(0, C.shape[0], C.shape[0])].sum(0) for _ in range(50)]
            T = np.stack(rows)
            batch = comp.score_batch(T, params)
            single = np.array([comp.score(t, params)[0] for t in rows])
            worst = max(worst, float(np.abs(batch - single).max()))
            ok &= bool(np.allclose(batch, single, atol=1e-9) and (batch >= 0).all() and (batch <= 1).all())
        rep.check("score: score == score_batch, in [0, 1]", ok and bool(totals), f"max diff {worst:.2e}")

        if a.dv:
            from ..dv.runtime import DVRuntime
            from ..validator.evaluate import run_models
            rt = DVRuntime(backend="chroot", root=a.dv, threads=cfg.dv.threads, batch_size=cfg.dv.batch_size)
            name = f"conf_{comp.name}_{params_sha256(params)[:10]}"

            def dv():
                for _, ev, err in run_models(comp, params, task, rt, os.path.join(work, "runs"), name, [("base", None)],
                                             log=os.path.join(work, "dv.log")):
                    rep.check("deepvariant: stock calls evaluate", ev is not None and ev.valid, err or (ev.error if ev else ""))
                    if ev is not None and ev.valid:
                        s, comps = comp.score(ev.counts.sum(0), params)
                        print(f"         stock DeepVariant composite {s:.4f} {json.dumps(comps, default=float)}")
            rep.run("deepvariant", dv)
    finally:
        if not a.workdir:
            shutil.rmtree(work, ignore_errors=True)
    print(f"conformance: {comp.name}: {'OK' if not rep.failures else f'{rep.failures} FAILED'}", flush=True)
    return rep.failures


if __name__ == "__main__":
    sys.exit(main())
