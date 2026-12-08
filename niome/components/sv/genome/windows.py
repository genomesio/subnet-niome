"""Deterministic selection of evaluation windows on GRCh38."""
from __future__ import annotations

import gzip
from dataclasses import dataclass, asdict

import numpy as np
import pysam

from ....config import Paths
from ..spec import TaskSpec
from ....seeding import rng


@dataclass
class Window:
    idx: int
    chrom: str
    start: int          # 0-based, inclusive
    end: int            # exclusive
    anchor: str         # clinvar | mendelian | random
    anchor_pos: int

    @property
    def name(self):
        return f"w{self.idx}"

    def to_dict(self):
        return asdict(self)


def load_clinvar(path, chroms):
    recs = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            c, s, e, t, vid, gene = line.rstrip("\n").split("\t")
            if c in chroms:
                recs.append((c, int(s), int(e), t, vid, gene))
    recs.sort(key=lambda r: (r[0], r[1], r[4]))
    return recs


def load_bed(path, chroms):
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[0] in chroms:
                out.append((f[0], int(f[1]), int(f[2]), f[3] if len(f) > 3 else ""))
    out.sort()
    return out


def n_fraction(seq: str) -> float:
    return (seq.count("N") + seq.count("n")) / max(1, len(seq))


def select_windows(seed: str, spec: TaskSpec, paths: Paths, fasta: pysam.FastaFile | None = None,
                   clinvar=None, genes=None) -> list[Window]:
    fa = fasta or pysam.FastaFile(paths.reference)
    chroms = [c for c in spec.chroms if c in fa.references]
    lengths = {c: fa.get_reference_length(c) for c in chroms}
    clinvar = clinvar if clinvar is not None else load_clinvar(paths.clinvar_sv, set(chroms))
    genes = genes if genes is not None else load_bed(paths.mendelian_bed, set(chroms))
    r = rng(seed, "windows")
    kinds = [k for k, _ in spec.anchor_mix]
    probs = np.array([p for _, p in spec.anchor_mix], float)
    probs /= probs.sum()
    clen = np.array([lengths[c] for c in chroms], float)
    L = spec.window_len
    chosen: list[Window] = []
    attempts = 0
    while len(chosen) < spec.n_windows:
        attempts += 1
        if attempts > spec.n_windows * 200:
            raise RuntimeError("could not place enough windows")
        kind = kinds[r.choice(len(kinds), p=probs)]
        if kind == "clinvar" and clinvar:
            c, s, e, *_ = clinvar[r.integers(len(clinvar))]
            anchor = s
        elif kind == "mendelian" and genes:
            c, s, e, _ = genes[r.integers(len(genes))]
            anchor = int(r.integers(s, max(s + 1, e)))
        else:
            kind = "random"
            c = chroms[r.choice(len(chroms), p=clen / clen.sum())]
            anchor = int(r.integers(0, lengths[c]))
        start = int(anchor - r.integers(spec.window_pad, L - spec.window_pad))
        start = max(0, min(start, lengths[c] - L))
        end = start + L
        if any(w.chrom == c and w.start < end + 10_000 and start < w.end + 10_000 for w in chosen):
            continue
        if n_fraction(fa.fetch(c, start, end)) > spec.max_n_frac:
            continue
        chosen.append(Window(len(chosen), c, start, end, kind, int(anchor)))
    chosen.sort(key=lambda w: (chroms.index(w.chrom), w.start))
    for i, w in enumerate(chosen):
        w.idx = i
    return chosen
