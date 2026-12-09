"""Build and score tasks of any component from the command line.

    niome-task  --seed s --out work/t [--component sv] [--windows 6] [--params '{"task": {...}}'] [--config C]
    niome-score --task work/t --calls SAMPLE=calls.vcf.gz [--calls P002=p2.vcf.gz ...] [--json out.json]
                (scored by the component, version and params recorded in the task's task.json)

``--calls`` takes ``SAMPLE_ID=VCF`` pairs (ids from the task's task.json); a single bare path is accepted when
the task has one sample. ``--windows N`` is shorthand for the sv param task.n_windows, ``--patients N`` for the
rd param design.n_patients. The component and its params default to the config (``ComponentSpec``).
"""
from __future__ import annotations

import argparse
import json
import sys

from ..config import Config
from . import get
from .base import params_sha256, read_task


def _params(a) -> dict:
    p = json.loads(a.params) if a.params else {}
    if getattr(a, "windows", None):
        p.setdefault("task", {})["n_windows"] = a.windows
    if getattr(a, "patients", None):
        p.setdefault("design", {})["n_patients"] = a.patients
    return p


def load(cfg: Config, name=None, extra=None):
    """(component, params): the config's component (or ``name``), its params merged with ``extra``."""
    n = name or cfg.component.name
    comp = get(n, cfg.paths)
    base = cfg.component.params if n == cfg.component.name else {}
    merged = json.loads(json.dumps(base))
    for k, v in (extra or {}).items():
        merged[k] = {**merged.get(k, {}), **v} if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
    return comp, comp.params(merged)


def task_main(argv=None):
    ap = argparse.ArgumentParser(prog="niome-task", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--component")
    ap.add_argument("--config")
    ap.add_argument("--params", help="JSON overrides of the component's params")
    ap.add_argument("--windows", type=int, help="sv: task.n_windows")
    ap.add_argument("--patients", type=int, help="rd: design.n_patients")
    ap.add_argument("--skip-resource-check", action="store_true")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    comp, params = load(cfg, a.component, _params(a))
    if not a.skip_resource_check:
        comp.verify_resources(params)
    import os
    os.makedirs(a.out, exist_ok=True)
    comp.build(a.seed, a.out, params)
    print(json.dumps({"component": comp.name, "version": comp.version, "params_sha256": params_sha256(params),
                      "out": a.out}))
    return 0


def score_task(task_dir: str, calls: dict, cfg: Config | None = None):
    """(component, params, EvalResult, (score, components)) for ``calls`` {sample id: vcf} on a built task,
    scored by the component and with the params named in the task's own task.json."""
    cfg = cfg or Config()
    doc = read_task(task_dir)
    comp, params = get(doc["component"], cfg.paths), doc["params"]
    if comp.version != doc["version"]:
        print(f"warning: task built by {comp.name} {doc['version']}, scoring with {comp.version}", file=sys.stderr)
    ev = comp.evaluate(task_dir, calls, params)
    return comp, params, ev, comp.score(ev.counts.sum(0), params)


def parse_calls(items: list[str], task_dir: str) -> dict:
    ids = [s["id"] for s in read_task(task_dir)["samples"]]
    out = {}
    for it in items:
        if "=" in it:
            k, v = it.split("=", 1)
        elif len(ids) == 1:
            k, v = ids[0], it
        else:
            raise SystemExit(f"task has samples {ids}: pass --calls ID=VCF for each")
        out[k] = v
    missing = [i for i in ids if i not in out]
    for i in missing:
        out[i] = None
    return out


def score_main(argv=None):
    ap = argparse.ArgumentParser(prog="niome-score", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task directory (with private/)")
    ap.add_argument("--calls", required=True, action="append", help="SAMPLE_ID=VCF (repeatable) or one VCF")
    ap.add_argument("--config", help="only its resource paths are used; params come from the task")
    ap.add_argument("--json", help="write the summary JSON here")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    comp, params, ev, (score, comps) = score_task(a.task, parse_calls(a.calls, a.task), cfg)
    print(f"composite {score:.4f}  " + "  ".join(f"{k} {v:.3f}" for k, v in comps.items()
                                                  if isinstance(v, (int, float))))
    if not ev.valid:
        print(f"INVALID: {ev.error}")
    strata = comp.summary(ev.counts.sum(0), params) if hasattr(comp, "summary") else {}
    for k, v in strata.items():
        print(f"  {k:24s} " + "  ".join(f"{m} {x:.3f}" if isinstance(x, float) else f"{m} {x}" for m, x in v.items()))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"component": comp.name, "valid": ev.valid, "error": ev.error, "n_calls": ev.n_calls,
                       "composite": score, "components": comps, "strata": strata, "detail": ev.detail}, fh,
                      indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(task_main())
