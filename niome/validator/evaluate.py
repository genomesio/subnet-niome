"""Score models on one task: make_examples once (shared), then one call_variants + postprocess per model."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

from ..config import Config
from ..dv.runtime import DVError, DVRuntime
from ..intervals import Intervals
from ..scoring.metrics import composite, evaluate
from ..scoring.vcfio import InvalidVCF, load_vcf
from ..strata import Labeler
from .king import Entry, priority


def output_fingerprint(calls_path: Optional[str], regions: Intervals) -> str:
    """Hash of the normalised scored content of a calls file (copy detection)."""
    if not calls_path:
        return ""
    try:
        svs = load_vcf(calls_path)
    except InvalidVCF:
        return ""
    rows = sorted((v.chrom, v.start, v.end, v.mtype, v.size, v.gt_count) for v in svs
                  if v.passed and regions.overlaps(v.chrom, v.start, v.end + 1))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest() if rows else ""


def score_entries(entries: list[Entry], task_dir: str, run_dir: str, cfg: Config, rt: DVRuntime,
                  task_name: str, labeler: Optional[Labeler] = None, log=print) -> None:
    conf = os.path.join(task_dir, "private", "confident.bed")
    truth = os.path.join(task_dir, "private", "truth.vcf.gz")
    regions = Intervals.read_bed(conf)
    if labeler is None:
        labeler = Labeler.from_paths(cfg.paths, chroms=regions.chroms())
    os.makedirs(run_dir, mode=0o700, exist_ok=True)
    dvlog = os.path.join(run_dir, "dv.log")
    rt.stage_reference(cfg.paths.reference)
    task_rel = rt.prepare_task(task_dir, task_name, log=dvlog)
    done: set[str] = set()
    for e in sorted(entries, key=priority):
        if not e.valid or e.model_hash in done:
            continue
        done.add(e.model_hash)
        out = os.path.join(run_dir, e.model_hash[:16] + ".vcf.gz")
        key = e.model_hash[:24]
        try:
            try:
                model_rel = None if e.is_base else rt.install_weights(e.npz_path, key, log=dvlog)
                rt.call(task_rel, model_rel, out, log=dvlog)
            except (DVError, OSError) as ex:
                e.fail("run", f"DeepVariant failed: {ex}")
                continue
            ev = evaluate(truth, out, conf, labeler, cfg.match)
            if not ev.valid:
                e.fail("run", ev.error)
                continue
            e.counts = ev.counts
            e.output_hash = output_fingerprint(out, regions)
            if not e.output_hash and not (e.is_base or e.is_king):
                e.fail("empty", "no calls in scored regions")
            log(f"[eval] {e.hotkey[:14]} {e.model_hash[:12]} calls={ev.n_calls} status={e.status}", flush=True)
        finally:
            rt.remove_model(key)
            for f in (out, out + ".tbi"):
                if os.path.exists(f):
                    os.remove(f)


def components(e: Entry, cfg: Config) -> dict:
    if not e.valid or e.counts is None:
        return {}
    return {k: float(v) for k, v in composite(e.counts.sum(0), cfg.weights)[1].items()}
