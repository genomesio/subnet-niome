"""Protocol v4 candidates: every planted SV as an exact allele, plus hard decoys.

Read-based discovery (``discover.py``) leaves 15-30% of planted SVs without a candidate,
mostly large insertions that 150 bp reads cannot assemble, so no weights could score them. In v4
the task builder writes the candidate set itself (``private/candidates.vcf.gz``, validator-only):

* **truth**: each planted SV, with its exact alleles (inversions written explicitly).
* **near-miss** (``decoy_near_ratio`` per SV): the same SV type a few bp away
  (``decoy_shift`` range) with a size outside the matcher's ``pctsize`` (factor ``decoy_size_lo`` or
  ``decoy_size_hi``). Its reads overlap the real event, so only the pileup tells the alleles apart.
* **phantom** (``decoy_phantom_ratio`` per SV): planter draws from the same distribution as the
  real SVs (same sequence generator, tandem-repeat motifs, dispersed copies, ClinVar loci) that are
  never applied to the haplotypes, at least ``decoy_gap`` bp from any real SV.

Candidates carry no field that says which kind they are, and the alleles of every kind come from
the same generators, so the reads are the only evidence. The candidate ceiling is 1.0; a model
scores by genotyping the real SVs and rejecting (0/0) the decoys. Decoys use their own RNG stream
(``rng(seed, "decoy", window)``), so reads and truth for a seed do not depend on them.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..config import TaskSpec
from .discover import Candidate
from .planter import PlantedSV, _fits, _random_seq, plan_svs, revcomp


def explicit_alleles(sv: PlantedSV, ref: str, offset: int) -> tuple[int, str, str]:
    """(1-based POS, REF, ALT) of a planted SV with explicit alleles; ``ref`` is the window sequence
    and ``offset`` its 0-based start. Matches ``planter.sv_to_vcf_fields`` except that an inversion
    is spelled out (REF = anchor + span, ALT = anchor + reverse complement)."""
    p, L = sv.pos, sv.length
    anchor = ref[p - 1].upper()
    if sv.svtype == "DEL":
        return offset + p, ref[p - 1:p + L].upper(), anchor
    if sv.svtype in ("INS", "DUP"):
        return offset + p, anchor, anchor + sv.alt_seq.upper()
    span = ref[p - 1:p + L].upper()
    return offset + p, span, span[0] + revcomp(span[1:])


def _clean(ref: str, s: int, e: int) -> bool:
    return "N" not in ref[max(0, s - 200):e + 200].upper()


def near_miss(r: np.random.Generator, sv: PlantedSV, ref: str, spec: TaskSpec) -> PlantedSV | None:
    """Same type as ``sv``, breakpoint shifted by ``decoy_shift`` bp, size outside pctsize."""
    lo_f, hi_f = spec.decoy_size_lo, spec.decoy_size_hi
    ranges = [lo_f, hi_f] if r.random() < 0.5 else [hi_f, lo_f]   # drawn side first, then the other
    factors = [float(r.uniform(*rg)) for rg in ranges]
    shift = int(r.integers(spec.decoy_shift[0], spec.decoy_shift[1] + 1)) * (1 if r.random() < 0.5 else -1)
    p = sv.pos + shift
    W, pad = len(ref), spec.window_pad
    for f in factors:
        L = int(round(sv.length * f))
        if sv.svtype == "INV":
            L = max(L, spec.inv_size_min)
        L = max(spec.size_min, min(L, spec.size_max))
        if min(L, sv.length) / max(L, sv.length) > lo_f[1]:  # clamping pulled it back into range
            continue
        end = p + L if sv.svtype in ("DEL", "INV", "DUP") else p + 1
        if p >= pad and end <= W - pad and _clean(ref, p, end):
            break
    else:
        return None
    if sv.svtype in ("DEL", "INV"):
        return PlantedSV(sv.svtype, p, L, origin="decoy")
    if sv.svtype == "DUP":
        return PlantedSV("DUP", p, L, alt_seq=ref[p:p + L], origin="decoy")
    seq = sv.alt_seq
    if L <= len(seq):
        seq = seq[:L]
    elif sv.origin == "trx" and sv.info.get("MOTIF"):
        m = sv.info["MOTIF"]
        seq = (m * (L // len(m) + 1))[:L]
    else:
        seq = seq + _random_seq(r, L - len(seq))
    return PlantedSV("INS", p, len(seq), alt_seq=seq, origin="decoy")


def phantoms(r: np.random.Generator, ref: str, spec: TaskSpec, real: list[PlantedSV], clinvar_local=()
             ) -> list[PlantedSV]:
    """``decoy_phantom_ratio * len(real)`` planter draws kept ``decoy_gap`` bp from every real SV."""
    n = int(round(spec.decoy_phantom_ratio * len(real)))
    if n <= 0:
        return []
    taken = [sv.ref_span for sv in real]
    out: list[PlantedSV] = []
    for _ in range(4):                                      # oversample; the gap filter drops some
        want = 2 * (n - len(out))
        sub = dataclasses.replace(spec, svs_per_window=(want, want))
        for sv in plan_svs(r, ref, sub, clinvar_local):
            if len(out) < n and _fits(sv.ref_span, taken, spec.decoy_gap):
                out.append(sv)
                taken.append(sv.ref_span)
        if len(out) >= n:
            break
    return out


def window_candidates(r: np.random.Generator, ref: str, chrom: str, offset: int, real: list[PlantedSV],
                      spec: TaskSpec, clinvar_local=()) -> tuple[list[Candidate], dict]:
    """Truth + near-miss + phantom candidates for one window; at most one candidate per POS
    (postprocess_variants aborts on two biallelic records at one start), truth first."""
    k, frac = int(spec.decoy_near_ratio), spec.decoy_near_ratio % 1   # e.g. 3.0 -> 3 per SV, 0.5 -> 50%
    near = [d for sv in real for _ in range(k + (r.random() < frac))
            for d in [near_miss(r, sv, ref, spec)] if d is not None]
    ph = phantoms(r, ref, spec, real, clinvar_local)
    out: list[Candidate] = []
    starts: set[int] = set()
    n = {"truth": 0, "near": 0, "phantom": 0}
    for kind, svs in (("truth", real), ("near", near), ("phantom", ph)):
        for sv in svs:
            pos, ref_a, alt_a = explicit_alleles(sv, ref, offset)
            if pos in starts:
                continue
            starts.add(pos)
            # one SRC for every kind: nothing but the reads distinguishes truth from decoy
            out.append(Candidate(chrom, pos, ref_a, alt_a, sv.svtype, "task"))
            n[kind] += 1
    return out, n
