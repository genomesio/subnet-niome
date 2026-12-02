"""Stratified, per-window counts -> composite score, plus paired window bootstrap.

Counts are kept per evaluation window and per stratum so that a validator can resample
windows (the unit of independence) when deciding whether a challenger beats the king.

Count columns (truvari convention: recall strata from truth labels, precision strata from call labels):
  0 TP_base   1 FN   2 TP_comp   3 FP   4 TP_base with correct GT   5 TP_comp with correct GT
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import SCORED_TYPES, SIZE_BINS, MatchParams, ScoreWeights
from ..intervals import Intervals
from ..strata import Labeler
from .matcher import match
from .vcfio import InvalidVCF, load_vcf

BIN_KEYS = [f"{t}:{lo}-{hi if hi < 10**9 else 'inf'}" for t in SCORED_TYPES for lo, hi in SIZE_BINS]
STRATA = ["all", "rare", "difficult"] + BIN_KEYS
SIDX = {k: i for i, k in enumerate(STRATA)}
TPB, FN, TPC, FP, TPB_GT, TPC_GT = range(6)
MAX_CALLS = 500_000


def f1(tpb, fn, tpc, fp):
    rec = tpb / (tpb + fn) if tpb + fn else 0.0
    prec = tpc / (tpc + fp) if tpc + fp else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


@dataclass
class EvalResult:
    counts: np.ndarray                    # (n_windows, n_strata, 6)
    windows: list
    valid: bool = True
    error: str = ""
    n_calls: int = 0
    extra: dict = field(default_factory=dict)

    def total(self):
        return self.counts.sum(axis=0)

    def summary(self, weights: ScoreWeights | None = None):
        tot = self.total()
        out = {"valid": self.valid, "error": self.error, "n_calls": self.n_calls,
               "composite": composite(tot, weights)[0] if self.valid else 0.0,
               "components": composite(tot, weights)[1] if self.valid else {}}
        out["strata"] = {}
        for k, i in SIDX.items():
            c = tot[i]
            if c[TPB] + c[FN] + c[TPC] + c[FP] == 0:
                continue
            out["strata"][k] = {"TP": int(c[TPB]), "FN": int(c[FN]), "TP_comp": int(c[TPC]), "FP": int(c[FP]),
                                "recall": c[TPB] / max(1, c[TPB] + c[FN]),
                                "precision": c[TPC] / max(1, c[TPC] + c[FP]),
                                "f1": f1(*c[:4]),
                                "gt_concordance": c[TPB_GT] / c[TPB] if c[TPB] else 0.0}
        return out


def strict_counts(c: np.ndarray) -> tuple:
    """(truth, FN, FP) with genotype-strict matching: a TP whose genotype is wrong is a FN *and* a FP."""
    truth = c[..., TPB] + c[..., FN]
    fn = c[..., FN] + c[..., TPB] - c[..., TPB_GT]
    fp = c[..., FP] + c[..., TPC] - c[..., TPC_GT]
    return truth, fn, fp


def error_score(c: np.ndarray):
    """v4 component: max(0, 1 - (FN + FP) / truth), genotype-strict. 0 when there is no truth."""
    truth, fn, fp = (np.asarray(x, dtype=float) for x in strict_counts(c))
    s = np.divide(truth - fn - fp, truth, out=np.zeros_like(truth), where=truth > 0)
    s = np.maximum(s, 0.0)
    return float(s) if s.ndim == 0 else s


def composite(tot: np.ndarray, weights: ScoreWeights | None = None):
    """tot: (n_strata, 6) summed counts -> (score in [0,1], components). Components are genotype-strict
    error scores (``error_score``); ``f1`` and ``gt_concordance`` are informational, not weighted."""
    w = weights or ScoreWeights()
    # a bin counts once it has truth or calls: false positives in a bin with no truth score 0
    bins = [error_score(tot[SIDX[k]]) for k in BIN_KEYS
            if tot[SIDX[k], TPB] + tot[SIDX[k], FN] + tot[SIDX[k], FP] > 0]
    a = tot[SIDX["all"]]
    comp = {
        "macro": float(np.mean(bins)) if bins else 0.0,
        "rare": error_score(tot[SIDX["rare"]]),
        "difficult": error_score(tot[SIDX["difficult"]]),
        "all": error_score(a),
        "f1": f1(*a[:4]),
        "gt_concordance": float(a[TPB_GT] / a[TPB]) if a[TPB] else 0.0,
    }
    score = w.macro * comp["macro"] + w.rare * comp["rare"] + w.difficult * comp["difficult"]
    return float(score), comp


def composite_batch(tots: np.ndarray, weights: ScoreWeights | None = None) -> np.ndarray:
    """Vectorised composite for (R, n_strata, 6) resampled totals."""
    w = weights or ScoreWeights()
    t = tots.astype(float)
    bidx = [SIDX[k] for k in BIN_KEYS]
    be = error_score(t[:, bidx])
    present = (t[:, bidx, TPB] + t[:, bidx, FN] + t[:, bidx, FP]) > 0
    macro = np.divide((be * present).sum(1), present.sum(1), out=np.zeros(len(t)), where=present.sum(1) > 0)
    rare = error_score(t[:, SIDX["rare"]])
    diff = error_score(t[:, SIDX["difficult"]])
    return w.macro * macro + w.rare * rare + w.difficult * diff


def paired_bootstrap(a: np.ndarray, b: np.ndarray, reps: int, rng: np.random.Generator,
                     weights: ScoreWeights | None = None, alpha: float = 0.05):
    """Resample windows jointly; return (observed diff a-b, lower CI, upper CI, P(diff<=0))."""
    W = a.shape[0]
    idx = rng.integers(0, W, size=(reps, W))
    sa = composite_batch(a[idx].sum(1), weights)
    sb = composite_batch(b[idx].sum(1), weights)
    d = sa - sb
    obs = composite(a.sum(0), weights)[0] - composite(b.sum(0), weights)[0]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(obs), float(lo), float(hi), float((d <= 0).mean())


def evaluate(truth_vcf: str, calls_vcf: str | None, confident_bed: str, labeler: Labeler,
             params: MatchParams | None = None) -> EvalResult:
    p = params or MatchParams()
    include = Intervals.read_bed(confident_bed)
    windows = list(include.items())
    chroms = set(include.chroms())
    nW = len(windows)
    counts = np.zeros((nW, len(STRATA), 6), np.int64)
    truth = load_vcf(truth_vcf, chroms=chroms)
    if calls_vcf is None:
        calls, err = [], "no output"
    else:
        try:
            calls, err = load_vcf(calls_vcf, max_records=MAX_CALLS), ""
        except InvalidVCF as e:
            calls, err = [], str(e)
    if err:
        res = EvalResult(counts, windows, valid=False, error=err)
        _fill(res, truth, [], match(truth, [], p, include), include, labeler)
        return res
    m = match(truth, calls, p, include)
    res = EvalResult(counts, windows, n_calls=len(calls))
    _fill(res, truth, calls, m, include, labeler)
    return res


def _keys(v, labeler):
    lo, hi = v.boundaries()
    return [SIDX[k] for k in labeler.strata(v.chrom, lo, hi, v.svtype, v.size) if k in SIDX]


def _widx(include, v):
    i = include.containing(v.chrom, v.start)
    if i is None:
        return None
    offset = 0
    for c in include.chroms():
        if c == v.chrom:
            return offset + i
        offset += len(include._starts[c])
    return None


def _fill(res, truth, calls, m, include, labeler):
    C = res.counts
    for b, c, gt_ok in m.tp_base:
        wb, wc = _widx(include, truth[b]), _widx(include, calls[c])
        if wb is not None:
            for s in _keys(truth[b], labeler):
                C[wb, s, TPB] += 1
                C[wb, s, TPB_GT] += gt_ok
        if wc is not None:
            for s in _keys(calls[c], labeler):
                C[wc, s, TPC] += 1
                C[wc, s, TPC_GT] += gt_ok
    for b in m.fn:
        w = _widx(include, truth[b])
        if w is not None:
            for s in _keys(truth[b], labeler):
                C[w, s, FN] += 1
    for c in m.fp:
        w = _widx(include, calls[c])
        if w is not None:
            for s in _keys(calls[c], labeler):
                C[w, s, FP] += 1
