"""Vectorised Illumina-like paired-end read simulator over a diploid window."""
from __future__ import annotations

import numpy as np

from ..config import TaskSpec

_LUT = np.zeros(256, np.uint8)
for a, b in zip(b"ACGTN", b"TGCAN"):
    _LUT[a] = b
_BASES = np.frombuffer(b"ACGT", np.uint8)


def _rc(arr: np.ndarray) -> np.ndarray:
    return _LUT[arr][:, ::-1]


def _errors(r, reads: np.ndarray, spec: TaskSpec):
    """Apply position-dependent substitution errors; return (reads, phred qualities)."""
    n, L = reads.shape
    perr = np.linspace(spec.err_start, spec.err_end, L)[None, :] * r.lognormal(0, 0.35, size=(n, 1))
    perr = np.clip(perr, 1e-4, 0.25)
    hit = r.random((n, L)) < perr
    if hit.any():
        idx = np.nonzero(hit)
        cur = reads[idx]
        shift = r.integers(1, 4, size=len(cur))
        pos = np.searchsorted(_BASES, cur).clip(0, 3)
        reads[idx] = np.where(np.isin(cur, _BASES), _BASES[(pos + shift) % 4], cur)
    q = np.clip(np.round(-10 * np.log10(perr) + r.normal(0, 2, size=(n, L))), 2, 41).astype(np.uint8)
    q[hit] = np.minimum(q[hit], r.integers(2, 20, size=int(hit.sum())).astype(np.uint8))
    return reads, q


def simulate_pairs(r: np.random.Generator, haps: tuple[str, str], spec: TaskSpec):
    """Yield (r1_seq, r1_qual, r2_seq, r2_qual) byte arrays for both haplotypes.

    Fragments are sampled uniformly on each haplotype at coverage/2; R1 is the forward
    end of the fragment on a random strand.
    """
    L = spec.read_len
    out = []
    for hap in haps:
        h = np.frombuffer(hap.encode(), np.uint8)
        H = len(h)
        n = int(round(spec.coverage / 2 * H / (2 * L)))
        frag = np.clip(np.round(r.normal(spec.insert_mean, spec.insert_sd, size=n)).astype(int), L + 1, H - 1)
        start = (r.random(n) * (H - frag)).astype(int)
        cols = np.arange(L)[None, :]
        left = h[start[:, None] + cols]
        right_start = start + frag - L
        right = _rc(h[right_start[:, None] + cols])
        flip = r.random(n) < 0.5
        r1 = np.where(flip[:, None], right, left)
        r2 = np.where(flip[:, None], left, right)
        r1, q1 = _errors(r, r1.copy(), spec)
        r2, q2 = _errors(r, r2.copy(), spec)
        out.append((r1, q1, r2, q2))
    r1 = np.concatenate([o[0] for o in out])
    q1 = np.concatenate([o[1] for o in out])
    r2 = np.concatenate([o[2] for o in out])
    q2 = np.concatenate([o[3] for o in out])
    return r1, q1, r2, q2


def write_fastq(path1, path2, pairs_by_window, r: np.random.Generator):
    """Write shuffled, opaquely-named pairs from all windows. Returns number of pairs."""
    r1 = np.concatenate([p[0] for p in pairs_by_window])
    q1 = np.concatenate([p[1] for p in pairs_by_window])
    r2 = np.concatenate([p[2] for p in pairs_by_window])
    q2 = np.concatenate([p[3] for p in pairs_by_window])
    n = len(r1)
    order = r.permutation(n)
    names = r.integers(0, 2**63, size=n, dtype=np.int64)
    with open(path1, "w") as f1, open(path2, "w") as f2:
        for i, j in enumerate(order):
            nm = f"r{names[i]:016x}"
            f1.write(f"@{nm}/1\n{r1[j].tobytes().decode()}\n+\n{(q1[j] + 33).tobytes().decode()}\n")
            f2.write(f"@{nm}/2\n{r2[j].tobytes().decode()}\n+\n{(q2[j] + 33).tobytes().decode()}\n")
    return n
