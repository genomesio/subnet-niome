"""Genome-wide region pools for the per-round draws (protocol 6). The repo ships only templates (panel and homolog
regions, the catalogue, params); every other coordinate of a round is drawn here or in stress.py from the round
seed, out of pinned GIAB v3.3 BEDs. Training tasks use the same code with a miner-chosen seed.

  pick_controls   control regions: ``controls.n_regions`` stretches of "easy" sequence (GIAB
                  Union/notinalldifficultregions: outside repeats, segmental duplications, low mappability, extreme
                  GC and the MHC), autosomes only, at least ``min_bp`` long and cut to at most ``max_bp``, no N
                  bases, never within the avoid buffers. A control SNV goes in one of them (design.control_variant).
  Avoid           buffers around regions (1 Mb around panel, homolog and earlier picks) with a full interval
                  overlap test.

Every draw uses a labelled ``rng_for(seed, ...)`` stream; pools are read in file order from the pinned BED and
sorted before shuffling, so a pick is a pure function of (seed, params, pinned files).
"""
from __future__ import annotations

import os
from bisect import bisect_left
from pathlib import Path

from .common import log, rng_for
from .stress import AUTOSOMES, _read_bed

EASY_FILE = "Union/GRCh38_notinalldifficultregions.bed.gz"
BUFFER_BP = 1_000_000

_EASY_CACHE: dict = {}


class Avoid:
    """Buffers around regions; ``hits`` is true when a BED interval [s, e) overlaps any buffer at all (not only its
    start)."""

    def __init__(self, regions=(), bp: int = BUFFER_BP):
        self.by_chrom: dict[str, list[tuple[int, int]]] = {}
        self.add(regions, bp)

    def add(self, regions, bp: int = BUFFER_BP):
        """regions: dicts with chrom and 1-based inclusive start / end."""
        for x in regions:
            self.by_chrom.setdefault(x["chrom"], []).append((x["start"] - bp, x["end"] + bp))
        return self

    def hits(self, chrom: str, s: int, e: int) -> bool:
        """[s, e) 0-based half-open, as in a BED file: bases s+1..e."""
        return any(s + 1 <= b and e >= a for a, b in self.by_chrom.get(chrom, ()))


class IntervalIndex:
    """Overlap queries against a BED pool whose intervals may overlap each other (several files merged)."""

    def __init__(self, ivs):
        by = {}
        for c, s, e in ivs:
            by.setdefault(c, []).append((s, e))
        self.starts, self.maxend = {}, {}
        for c, xs in by.items():
            xs.sort()
            self.starts[c] = [s for s, _ in xs]
            m, run = [], -1
            for _, e in xs:
                run = max(run, e)
                m.append(run)
            self.maxend[c] = m

    def overlaps(self, chrom: str, s: int, e: int) -> bool:
        """Does [s, e) (0-based half-open) overlap any interval of the pool?"""
        st = self.starts.get(chrom)
        if not st:
            return False
        i = bisect_left(st, e)          # intervals starting before e
        return i > 0 and self.maxend[chrom][i - 1] > s


def easy_intervals(giab_dir: Path, min_bp: int) -> list[tuple[str, int, int]]:
    """Autosomal easy intervals of at least min_bp, in file order (cached per process)."""
    key = (str(giab_dir), min_bp)
    if key not in _EASY_CACHE:
        _EASY_CACHE[key] = [iv for iv in _read_bed(Path(giab_dir) / os.path.basename(EASY_FILE))
                            if iv[2] - iv[1] >= min_bp]
    return _EASY_CACHE[key]


def pick_controls(seed: str, cp: dict, avoid: Avoid, fa, giab_dir: Path) -> list[dict]:
    """``cp["n_regions"]`` control regions for the round, 1-based inclusive, named CTRL_01... in genome order. Each
    region and its 1 Mb buffer is added to ``avoid``, so later picks (and the stress windows) keep away from it."""
    n, lo, hi = int(cp["n_regions"]), int(cp["min_bp"]), int(cp["max_bp"])
    if n < 1:
        return []
    if not 0 < lo <= hi:
        raise ValueError("controls: need 0 < min_bp <= max_bp")
    r = rng_for(seed, "control-pick")
    ivs = sorted(easy_intervals(giab_dir, lo), key=lambda iv: (AUTOSOMES.index(iv[0]), iv[1], iv[2]))
    r.shuffle(ivs)
    out = []
    for chrom, s, e in ivs:
        if avoid.hits(chrom, s, e):
            continue
        span = min(e - s, hi)
        a = r.randint(s, e - span)               # 0-based start of the cut
        if "N" in fa.fetch(chrom, a, a + span).upper():
            continue
        reg = {"chrom": chrom, "start": a + 1, "end": a + span}
        out.append(reg)
        avoid.add([reg])
        if len(out) == n:
            break
    if len(out) < n:
        raise ValueError(f"controls: only {len(out)} of {n} easy regions outside the buffers")
    out.sort(key=lambda x: (AUTOSOMES.index(x["chrom"]), x["start"]))
    out = [{"name": f"CTRL_{i + 1:02d}", **x} for i, x in enumerate(out)]
    log("controls", ", ".join(f"{x['chrom']}:{x['start']}-{x['end']}" for x in out))
    return out
