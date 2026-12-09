"""Labels used to stratify both truth SVs and calls (rare-disease relevance, difficult regions)."""
from __future__ import annotations

from ...config import Paths
from .spec import SIZE_BINS
from ...intervals import Intervals
from .genome.windows import load_bed, load_clinvar

RARE_PAD = 500
DIFFICULT_PAD = 100


def size_bin(size: int) -> str:
    for lo, hi in SIZE_BINS:
        if lo <= size < hi:
            return f"{lo}-{hi if hi < 10**9 else 'inf'}"
    return "lt50"


def scored_type(svtype: str) -> str:
    return "INS" if svtype in ("INS", "DUP") else svtype


class Labeler:
    def __init__(self, genes: Intervals, clinvar_bp: Intervals, difficult: Intervals):
        self.genes, self.clinvar_bp, self.difficult = genes, clinvar_bp, difficult

    @classmethod
    def from_paths(cls, paths: Paths, chroms=None):
        chroms = set(chroms) if chroms else None
        allc = chroms or {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
        genes = Intervals.from_list((c, s, e) for c, s, e, _ in load_bed(paths.mendelian_bed, allc))
        cv = Intervals()
        for c, s, e, *_ in load_clinvar(paths.clinvar_sv, allc):
            cv.add(c, s, s + 1)
            cv.add(c, max(s, e - 1), max(s, e - 1) + 1)
        return cls(genes, cv.finalize(), Intervals.read_bed(paths.difficult_bed, chroms=chroms))

    @classmethod
    def empty(cls):
        e = Intervals().finalize()
        return cls(e, e, e)

    def rare(self, chrom, start, end) -> bool:
        return (self.genes.overlaps(chrom, start - RARE_PAD, end + RARE_PAD)
                or self.clinvar_bp.overlaps(chrom, start - RARE_PAD, end + RARE_PAD))

    def is_difficult(self, chrom, start, end) -> bool:
        return self.difficult.overlaps(chrom, start - DIFFICULT_PAD, end + DIFFICULT_PAD)

    def strata(self, chrom, start, end, svtype, size) -> list[str]:
        """Strata keys a variant belongs to (always includes 'all')."""
        keys = ["all"]
        t = scored_type(svtype)
        b = size_bin(size)
        if t in ("DEL", "INS", "INV") and b != "lt50":
            keys.append(f"{t}:{b}")
        if self.rare(chrom, start, end):
            keys.append("rare")
        if self.is_difficult(chrom, start, end):
            keys.append("difficult")
        return keys
