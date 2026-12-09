"""Score models on one task: DeepVariant once per sample for candidate/example generation (shared), then per
model and per sample call_variants + postprocess (task.json ``call_mode``), then the task component's
``evaluate`` on the per-sample VCFs."""
from __future__ import annotations

import os
from typing import Iterator, Optional

from ..components.base import EvalResult, TaskComponent, read_task
from ..config import Config
from ..dv.runtime import DVError, DVRuntime
from .king import Entry, priority


def prepare(comp: TaskComponent, params: dict, task_dir: str, rt: DVRuntime, task_name: str,
            log: Optional[str] = None) -> tuple[dict, dict]:
    """Stage the reference and make examples for every sample. Returns (task.json, {sample id: exchange rel})."""
    task = read_task(task_dir)
    rt.stage_reference(comp.reference(params))
    rels = {s["id"]: rt.prepare_sample(task_dir, s, f"{task_name}/{s['id']}", task["call_mode"],
                                       task.get("call_options"), log=log) for s in task["samples"]}
    return task, rels


def run_models(comp: TaskComponent, params: dict, task_dir: str, rt: DVRuntime, run_dir: str, task_name: str,
               models: list[tuple[str, Optional[str]]], log: Optional[str] = None,
               keep_calls: bool = False) -> Iterator[tuple[str, Optional[EvalResult], str]]:
    """models: (key, npz path or None for stock DeepVariant). Yields (key, EvalResult, "") or
    (key, None, error) when DeepVariant fails on that model. Calls are deleted unless ``keep_calls``."""
    os.makedirs(run_dir, mode=0o700, exist_ok=True)
    task, rels = prepare(comp, params, task_dir, rt, task_name, log)
    by_id = {s["id"]: s for s in task["samples"]}
    for key, npz in models:
        outs = {}
        try:
            try:
                model_rel = rt.install_weights(npz, key, log=log) if npz else None
                for sid, rel in rels.items():
                    outs[sid] = os.path.join(run_dir, f"{key[:16]}_{sid}.vcf.gz")
                    rt.call_sample(rel, model_rel, outs[sid], task["call_mode"], by_id[sid], log=log)
            except (DVError, OSError) as ex:
                yield key, None, f"DeepVariant failed: {ex}"
                continue
            try:
                ev = comp.evaluate(task_dir, outs, params)
            except Exception as ex:  # noqa: BLE001  a component bug on one model must not fail the epoch
                yield key, None, f"evaluate failed: {type(ex).__name__}: {ex}"
                continue
            yield key, ev, ""
        finally:
            if npz:
                rt.remove_model(key)
            if not keep_calls:
                for f in outs.values():
                    for x in (f, f + ".tbi"):
                        if os.path.exists(x):
                            os.remove(x)


def score_entries(entries: list[Entry], task_dir: str, run_dir: str, cfg: Config, rt: DVRuntime,
                  task_name: str, log=print) -> None:
    comp, params = cfg.task_component()
    todo, done = [], set()
    for e in sorted(entries, key=priority):
        if e.valid and e.model_hash not in done:
            done.add(e.model_hash)
            todo.append(e)
    by_key = {e.model_hash[:24]: e for e in todo}
    models = [(k, None if e.is_base else e.npz_path) for k, e in by_key.items()]
    os.makedirs(run_dir, mode=0o700, exist_ok=True)
    for key, ev, err in run_models(comp, params, task_dir, rt, run_dir, task_name, models,
                                   log=os.path.join(run_dir, "dv.log")):
        e = by_key[key]
        if ev is None:
            e.fail("run", err)
            continue
        if not ev.valid:
            e.fail("run", ev.error)
            continue
        e.counts = ev.counts
        e.output_hash = ev.output_hash
        if not e.output_hash and not (e.is_base or e.is_king):
            e.fail("empty", "no calls in scored regions")
        log(f"[eval] {e.hotkey[:14]} {e.model_hash[:12]} calls={ev.n_calls} status={e.status}", flush=True)


def components(e: Entry, comp: TaskComponent, params: dict) -> dict:
    if not e.valid or e.counts is None:
        return {}
    return {k: float(v) for k, v in comp.score(e.counts.sum(0), params)[1].items()
            if isinstance(v, (int, float)) and v is not None}
