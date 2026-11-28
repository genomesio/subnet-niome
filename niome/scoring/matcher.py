"""Truvari-bench-compatible SV matcher (pctseq=0, pick=single), dependency-free and deterministic.

Semantics reproduced from truvari 5.x ``bench``:
  * filtering   base: size < sizemin dropped; comp: size < sizefilt dropped; both: size > sizemax dropped;
                non-PASS dropped when pass_only; BND / unknown types dropped (not scored in this subnet)
  * include     an entry is kept only if it lies within one include interval
                (start >= s and end <= e-1; for INS end < e-1 is relaxed to end <= e-1 + 0 as truvari)
  * candidate   same type (DUP==INS), within refdist, sizesim >= pctsize, recip-overlap >= pctovl
  * score       (sizesim + reciprocal_overlap(INS inflated)) / 3 * 100   (seqsim = 0)
  * pick        greedy one-to-one by (score, -|start dist|, -|end dist|) within chunks
                (chunks break where the next entry starts > chunksize past the running end)
  * counting    unmatched comp calls with size < sizemin are neither TP nor FP
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import MatchParams
from ..intervals import Intervals
from .vcfio import SV

SCORABLE = {"DEL", "INS", "DUP", "INV"}


@dataclass
class MatchResult:
    tp_base: list = field(default_factory=list)   # (base_idx, comp_idx, gt_ok)
    fn: list = field(default_factory=list)        # base_idx
    fp: list = field(default_factory=list)        # comp_idx
    base: list = field(default_factory=list)
    comp: list = field(default_factory=list)

    def summary(self):
        tp = len(self.tp_base)
        fp, fn = len(self.fp), len(self.fn)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        gt_ok = sum(1 for _, _, g in self.tp_base if g)
        return {"TP": tp, "FP": fp, "FN": fn, "precision": prec, "recall": rec, "f1": f1,
                "gt_concordance": gt_ok / tp if tp else 0.0}


def _within(sv: SV, include: Intervals | None) -> bool:
    if include is None:
        return True
    i = include.containing(sv.chrom, sv.start)
    if i is None:
        i = include.containing(sv.chrom, sv.start + 1)
        if i is None or include._starts[sv.chrom][i] != sv.start + 1:
            return False
    rstart = include._starts[sv.chrom][i]
    rend = include._ends[sv.chrom][i] - 1
    if sv.start in (rstart - 1, rstart) and sv.end == rend:
        return True
    if sv.start < rstart:
        return False
    return sv.end < rend if sv.svtype == "INS" else sv.end <= rend


def _filter(svs, include, p: MatchParams, base: bool, sizemax: int):
    keep = []
    for i, v in enumerate(svs):
        if v.svtype not in SCORABLE:
            continue
        if p.pass_only and not v.passed and not base:
            continue
        if v.size > sizemax or v.size < (p.sizemin if base else p.sizefilt):
            continue
        if not _within(v, include):
            continue
        keep.append(i)
    return keep


def _sizesim(a, b):
    if a == 0 or b == 0:
        if a == b:
            return 1.0
        a, b = max(a, 1), max(b, 1)
    return min(a, b) / max(a, b)


def _recip(a0, a1, b0, b1):
    s, e = max(a0, b0), min(a1, b1)
    return (e - s) / max(a1 - a0, b1 - b0) if s < e else 0.0


def pair_score(b: SV, c: SV, p: MatchParams):
    """Return (score, st_dist, ed_dist) if c is a valid match for b else None."""
    if not p.typeignore and b.mtype != c.mtype:
        return None
    if not (max(b.start - p.refdist, c.start) < min(b.end + p.refdist, c.end)):
        return None
    ss = _sizesim(b.size, c.size)
    if ss < p.pctsize:
        return None
    ov = _recip(*b.boundaries(True), *c.boundaries(True))
    if ov < p.pctovl:
        return None
    return (ss + ov) / 3.0 * 100, b.start - c.start, b.end - c.end


def _chunks(base_idx, comp_idx, base, comp, chunksize):
    ev = [(base[i].chrom, base[i].start, 0, i) for i in base_idx] + \
         [(comp[i].chrom, comp[i].start, 1, i) for i in comp_idx]
    ev.sort()
    cur_b, cur_c = [], []
    cur_chrom, cur_end = None, 0
    for chrom, start, kind, i in ev:
        if cur_chrom is not None and (chrom != cur_chrom or (cur_end and cur_end + chunksize < start)):
            yield cur_b, cur_c
            cur_b, cur_c, cur_end = [], [], 0
        cur_chrom = chrom
        v = base[i] if kind == 0 else comp[i]
        cur_end = max(cur_end, v.end)
        (cur_b if kind == 0 else cur_c).append(i)
    if cur_b or cur_c:
        yield cur_b, cur_c


def match(base: list[SV], comp: list[SV], params: MatchParams | None = None,
          include: Intervals | None = None, sizemax: int = 100_000, chunksize: int = 1000) -> MatchResult:
    p = params or MatchParams()
    bi = _filter(base, include, p, True, sizemax)
    ci = _filter(comp, include, p, False, sizemax)
    res = MatchResult(base=base, comp=comp)
    for cb, cc in _chunks(bi, ci, base, comp, chunksize):
        cands = []
        for b in cb:
            for c in cc:
                s = pair_score(base[b], comp[c], p)
                if s is not None:
                    sc, sd, ed = s
                    cands.append((-sc, abs(sd), abs(ed), b, c))
        cands.sort()
        used_b, used_c = set(), set()
        for _, _, _, b, c in cands:
            if b in used_b or c in used_c:
                continue
            used_b.add(b)
            used_c.add(c)
            res.tp_base.append((b, c, base[b].gt_count == comp[c].gt_count))
        res.fn.extend(b for b in cb if b not in used_b)
        res.fp.extend(c for c in cc if c not in used_c and comp[c].size >= p.sizemin)
    return res
