"""Rewrite deletion-spanning split reads as single gapped alignments (protocol v4).

With 150 bp reads, ``minimap2 -ax sr`` represents a deletion longer than a few dozen bp as a split
read: a primary alignment plus one supplementary (``SA``) piece on the same chromosome and strand,
separated by a reference gap. DeepVariant only counts alleles that appear inside a read's CIGAR, so
such deletions get no candidate and no supporting reads, whatever the model weights are.

``merge_splits`` turns every such primary into one alignment ``<left>M <gap>D <right>M`` (the read's
query bases are unchanged; overlap between the two pieces is trimmed from the right piece) and drops
the merged read's supplementary record. Deterministic, BAM-only (no truth, no reference): every
validator and miner derive identical reads from the same alignment.
"""
from __future__ import annotations

import os
import re

import pysam

CIG = re.compile(r"(\d+)([MIDNSHP=X])")
OPS = {c: i for i, c in enumerate("MIDNSHP=X")}
QCONS = {0, 1, 4, 7, 8}   # ops consuming query
RCONS = {0, 2, 3, 7, 8}   # ops consuming reference
ALN_Q = {0, 1, 7, 8}      # aligned (non-clip) ops consuming query

MIN_MAPQ = 20
MAX_QGAP = 20             # unaligned read bases allowed between the pieces (become an insertion)
MAX_OVERLAP = 30          # read bases both pieces claim (microhomology), trimmed from the right piece


def _parse(cig: str):
    return [(OPS[o], int(n)) for n, o in CIG.findall(cig)]


def _split_clips(ops):
    lead = ops[0][1] if ops and ops[0][0] in (4, 5) else 0
    trail = ops[-1][1] if len(ops) > 1 and ops[-1][0] in (4, 5) else 0
    return lead, ops[(1 if lead else 0):(len(ops) - 1 if trail else len(ops))]


def _qlen(core):
    return sum(n for op, n in core if op in ALN_Q)


def _rlen(core):
    return sum(n for op, n in core if op in RCONS)


def _trim_start(core, nq):
    """Drop the first ``nq`` query bases of an aligned op list -> (ops, reference bases skipped)."""
    out, rskip = [], 0
    for op, n in core:
        if nq > 0 and op in QCONS:
            take = min(n, nq)
            nq -= take
            if op in RCONS:
                rskip += take
            n -= take
            if n == 0:
                continue
        elif nq > 0 and op in RCONS:
            rskip += n
            continue
        out.append((op, n))
    while out and out[0][0] in (1, 2):   # an alignment may not start with I/D
        if out[0][0] == 2:
            rskip += out[0][1]
        out = out[1:]
    return out, rskip


def merged_alignment(a: pysam.AlignedSegment, min_del: int, max_del: int):
    """(new reference_start, new cigartuples) for a primary split read spanning a deletion, else None."""
    if not a.has_tag("SA") or not a.cigartuples or a.cigartuples[0][0] == 5 or a.cigartuples[-1][0] == 5:
        return None
    sa = [e for e in a.get_tag("SA").rstrip(";").split(";") if e]
    if len(sa) != 1:
        return None
    f = sa[0].split(",")
    if len(f) < 5:
        return None
    chrom, pos, strand, cig, mapq = f[:5]
    if chrom != a.reference_name or (strand == "-") != a.is_reverse or int(mapq) < MIN_MAPQ:
        return None
    p_lead, p_core = _split_clips(a.cigartuples)
    s_lead, s_core = _split_clips(_parse(cig))
    if not p_core or not s_core:
        return None
    pieces = sorted([(a.reference_start, p_lead, p_core), (int(pos) - 1, s_lead, s_core)], key=lambda x: x[0])
    (l_start, l_lead, l_core), (r_start, r_lead, r_core) = pieces
    l_qend = l_lead + _qlen(l_core)
    if r_lead < l_lead:                  # read order disagrees with reference order: not a deletion
        return None
    overlap, qgap = max(0, l_qend - r_lead), max(0, r_lead - l_qend)
    if overlap > MAX_OVERLAP or qgap > MAX_QGAP:
        return None
    r_core, rskip = _trim_start(r_core, overlap)
    dlen = r_start + rskip - (l_start + _rlen(l_core))
    if not r_core or not (min_del <= dlen <= max_del):
        return None
    tail = a.infer_read_length() - (l_qend + qgap + _qlen(r_core))
    if tail < 0:
        return None
    ops = ([(4, l_lead)] if l_lead else []) + list(l_core) + ([(1, qgap)] if qgap else []) + [(2, dlen)] \
        + r_core + ([(4, tail)] if tail else [])
    return l_start, ops


def merge_splits(src: str, dst: str, min_del: int = 50, max_del: int = 100_000) -> int:
    """Coordinate-sorted ``src`` -> coordinate-sorted, indexed ``dst``. Returns reads merged."""
    new = {}
    with pysam.AlignmentFile(src) as fin:
        for a in fin.fetch(until_eof=True):
            if a.is_unmapped or a.is_secondary or a.is_supplementary or a.mapping_quality < MIN_MAPQ:
                continue
            m = merged_alignment(a, min_del, max_del)
            if m:
                new[(a.query_name, a.is_read1)] = m
    tmp = dst + ".unsorted.bam"
    with pysam.AlignmentFile(src) as fin, pysam.AlignmentFile(tmp, "wb", template=fin) as out:
        for a in fin.fetch(until_eof=True):
            key = (a.query_name, a.is_read1)
            if key in new:
                if a.is_supplementary:
                    continue
                if not a.is_secondary:
                    a.reference_start, a.cigartuples = new[key]
                    for t in ("SA", "NM", "MD"):
                        if a.has_tag(t):
                            a.set_tag(t, None)
            mate = (a.query_name, not a.is_read1)
            if a.is_paired and mate in new and not a.mate_is_unmapped:
                a.next_reference_start = new[mate][0]
            out.write(a)
    pysam.sort("--no-PG", "-o", dst, tmp)   # no @PG: it records host paths, the digest must not
    pysam.index(dst)
    os.remove(tmp)
    return len(new)
