"""``sv``: short-read structural-variant calling on simulated genomes (the v4 task), as a task component.

build     windows from ClinVar / Mendelian genes / random -> planted SVs -> 10x 2x150 reads -> minimap2
          (genome/task.py); one sample ``SAMPLE``; anchored calling on truth + decoy candidates
evaluate  truvari-style matching, stratified per window (scoring/metrics.py); counts (windows, strata, 6)
score     genotype-strict error rates: macro over type x size bins, rare, difficult (ScoreWeights)
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

import numpy as np

from ...config import MINIMAP2_VERSION, PROTOCOL_VERSION, RESOURCE_SHA256, Paths
from ...intervals import Intervals
from ...resources import reference_files, verify_files, verify_minimap2
from ..base import EvalResult, TaskComponent, write_files_json, write_task_json
from .spec import SVSpec, default_params

SAMPLE = "SAMPLE"


class SVComponent(TaskComponent):
    name = "sv"
    version = "4.0.0"

    def __init__(self, paths: Optional[Paths] = None):
        self.paths = paths or Paths()
        self._labelers: dict = {}

    def defaults(self) -> dict:
        return default_params()

    def spec(self, params: dict) -> SVSpec:
        return SVSpec.from_params(params, self.paths)

    def fingerprint(self, params: dict) -> dict:
        return {**super().fingerprint(params), "minimap2": MINIMAP2_VERSION, "resources": RESOURCE_SHA256}

    def verify_resources(self, params: dict, log=print) -> None:
        p = self.paths
        files = reference_files(p)
        files.update({k: (path, RESOURCE_SHA256[k]) for k, path in
                      (("difficult_bed", p.difficult_bed), ("mendelian_bed", p.mendelian_bed),
                       ("clinvar_sv", p.clinvar_sv))})
        verify_files(files, log)
        verify_minimap2()

    def reference(self, params: dict) -> str:
        return self.paths.reference

    # ---- build --------------------------------------------------------------------------------
    def build(self, seed: str, out_dir: str, params: dict, log=print) -> None:
        from .genome.task import build_task
        spec = self.spec(params)
        info = build_task(seed, out_dir, spec, log=log)
        write_task_json(out_dir, self, params, PROTOCOL_VERSION, "anchored",
                        [{"id": SAMPLE, "bam": "public/reads.bam", "regions": "public/regions.bed",
                          "candidates": "private/candidates.vcf.gz"}],
                        call_options={"min_len": spec.match.sizefilt},
                        task_id=info["task_id"], n_truth=info["n_truth"], n_windows=info["n_windows"],
                        candidates=info["candidates"], fingerprint=self.fingerprint(params))
        write_files_json(out_dir)

    # ---- evaluate -----------------------------------------------------------------------------
    def labeler(self, chroms):
        from .strata import Labeler
        key = tuple(sorted(chroms))
        if key not in self._labelers:
            self._labelers[key] = Labeler.from_paths(self.paths, chroms=key)
        return self._labelers[key]

    def evaluate(self, task_dir: str, calls: dict[str, Optional[str]], params: dict) -> EvalResult:
        from .scoring.metrics import evaluate
        spec = self.spec(params)
        conf = os.path.join(task_dir, "private", "confident.bed")
        regions = Intervals.read_bed(conf)
        vcf = calls.get(SAMPLE)
        ev = evaluate(os.path.join(task_dir, "private", "truth.vcf.gz"), vcf, conf, self.labeler(regions.chroms()),
                      spec.match)
        return EvalResult(ev.counts, ev.valid, ev.error, output_fingerprint(vcf, regions) if ev.valid else "",
                          ev.n_calls, {"windows": len(ev.windows)})

    def score(self, totals: np.ndarray, params: dict) -> tuple[float, dict]:
        from .scoring.metrics import composite
        return composite(totals, self.spec(params).weights)

    def score_batch(self, totals: np.ndarray, params: dict) -> np.ndarray:
        from .scoring.metrics import composite_batch
        return composite_batch(totals, self.spec(params).weights)

    def perfect_calls(self, task_dir: str) -> dict[str, str]:
        return {SAMPLE: os.path.join(task_dir, "private", "truth.vcf.gz")}

    def summary(self, totals: np.ndarray, params: dict) -> dict:
        """Per-stratum TP/FN/FP table for reports (niome-score, benchmark)."""
        from .scoring.metrics import EvalResult as SVResult
        return SVResult(totals[None], []).summary(self.spec(params).weights)["strata"]


def output_fingerprint(calls_path: Optional[str], regions: Intervals) -> str:
    """Hash of the normalised scored content of a calls file (copy detection)."""
    from .scoring.vcfio import InvalidVCF, load_vcf
    if not calls_path:
        return ""
    try:
        svs = load_vcf(calls_path)
    except InvalidVCF:
        return ""
    rows = sorted((v.chrom, v.start, v.end, v.mtype, v.size, v.gt_count) for v in svs
                  if v.passed and regions.overlaps(v.chrom, v.start, v.end + 1))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest() if rows else ""
