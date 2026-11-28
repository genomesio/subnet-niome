"""Plant structural variants (and background small variants) into a reference window.

Every SV is resolved to an exact haplotype edit, so the truth set is exact by
construction. Representation in the truth VCF (1-based POS, anchor base
convention):

  DEL  POS=p (anchor ref[p-1]), REF=ref[p-1:p+L], ALT=ref[p-1]              SVLEN=-L
  INS  POS=p, REF=ref[p-1], ALT=ref[p-1]+S                                  SVLEN=len(S)
  DUP  tandem copy of ref[p:p+L]; inserting the copy before p yields the same
       haplotype, so it is written as an INS at POS=p with SVTYPE=DUP.      SVLEN=L
  INV  ref[p:p+L] reverse-complemented; symbolic <INV>, POS=p, END=p+L      SVLEN=L

Coordinates inside this module are 0-based offsets into the window sequence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import TaskSpec

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


@dataclass
class PlantedSV:
    svtype: str          # DEL INS DUP INV
    pos: int             # 0-based window offset of the first affected ref base (INS: insertion point)
    length: int
    alt_seq: str = ""    # inserted sequence for INS/DUP
    origin: str = "novel"  # novel | clinvar | trx | dispersed | tandem_dup
    haps: tuple = (1, 1)  # presence on (hap0, hap1)
    clinvar_id: str = ""
    gene: str = ""
    info: dict = field(default_factory=dict)

    @property
    def gt(self):
        return "1/1" if all(self.haps) else "0/1"

    @property
    def ref_span(self):
        """Reference footprint [start, end) in window offsets."""
        if self.svtype in ("DEL", "INV"):
            return self.pos, self.pos + self.length
        return self.pos, self.pos + 1


def draw_size(r: np.random.Generator, spec: TaskSpec, lo=None, hi=None) -> int:
    lo = lo or spec.size_min
    hi = hi or spec.size_max
    u = r.random() ** spec.size_log_skew
    return int(round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))))


def _random_seq(r, n, gc=0.41):
    p = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])
    return BASES[r.choice(4, size=n, p=p)].tobytes().decode()


def _choose_type(r, spec):
    names = [t for t, _ in spec.sv_types]
    p = np.array([w for _, w in spec.sv_types], float)
    return names[r.choice(len(names), p=p / p.sum())]


def _fits(span, taken, gap):
    s, e = span
    return all(e + gap <= ts or s >= te + gap for ts, te in taken)


def plan_svs(r: np.random.Generator, ref: str, spec: TaskSpec, clinvar_local=()) -> list[PlantedSV]:
    """Choose SV types, sizes and positions for one window.

    clinvar_local: ClinVar records (type, start_off, end_off, vid, gene) whose start lies inside
    the window's plantable region. A subset is planted (with breakpoint jitter); the rest act as
    decoys so a lookup prior over ClinVar loci does not score.
    """
    W = len(ref)
    lo, hi = spec.window_pad, W - spec.window_pad
    n = int(r.integers(spec.svs_per_window[0], spec.svs_per_window[1] + 1))
    taken: list[tuple[int, int]] = []
    svs: list[PlantedSV] = []

    def ok_seq(s, e):
        seg = ref[max(0, s - 200):min(W, e + 200)]
        return seg.upper().count("N") == 0

    cands = list(clinvar_local)
    r.shuffle(cands)
    for t, cs, ce, vid, gene in cands:
        if len(svs) >= n or r.random() > spec.clinvar_frac * 2:
            continue
        L = ce - cs
        if t == "INS" or L < spec.size_min:
            L = draw_size(r, spec)
        if L > spec.size_max:
            continue
        if t == "INV" and L < spec.inv_size_min:
            continue
        p = int(cs + r.integers(-50, 51))
        span = (p, p + L if t in ("DEL", "INV", "DUP") else p + 1)
        if span[0] < lo or span[1] > hi or not _fits(span, taken, spec.min_sv_gap) or not ok_seq(*span):
            continue
        sv = PlantedSV(t, p, L, origin="clinvar", clinvar_id=vid, gene=gene)
        if t == "DUP":
            sv.alt_seq = ref[p:p + L]
        elif t == "INS":
            sv.alt_seq = _random_seq(r, L)
        svs.append(sv)
        taken.append(span)

    tries = 0
    while len(svs) < n and tries < 2000:
        tries += 1
        t = _choose_type(r, spec)
        if t == "INV":
            L = draw_size(r, spec, lo=spec.inv_size_min)
        elif t == "TRX":
            L = draw_size(r, spec, hi=min(spec.size_max, 3000))
        else:
            L = draw_size(r, spec)
        if tries > 1000:
            L = min(L, 2000)
        p = int(r.integers(lo, hi))
        span = (p, p + L) if t in ("DEL", "INV", "DUP") else (p, p + 1)
        if span[1] > hi or not _fits(span, taken, spec.min_sv_gap) or not ok_seq(*span):
            continue
        if t == "DEL":
            sv = PlantedSV("DEL", p, L)
        elif t == "INV":
            sv = PlantedSV("INV", p, L)
        elif t == "DUP":
            sv = PlantedSV("DUP", p, L, alt_seq=ref[p:p + L], origin="tandem_dup")
        elif t == "TRX":
            k = int(r.choice([2, 3, 4, 5, 6, 12, 24, 36, 48]))
            motif = ref[p - k:p].upper()
            reps = max(1, -(-L // k))
            seq = (motif * reps)[:max(L, spec.size_min)]
            sv = PlantedSV("INS", p, len(seq), alt_seq=seq, origin="trx", info={"MOTIF": motif})
        else:
            if r.random() < 0.3:
                src = int(r.integers(spec.window_pad, W - spec.window_pad - L)) if W - 2 * spec.window_pad > L else None
                if src is None:
                    continue
                seq = ref[src:src + L].upper()
                if r.random() < 0.5:
                    seq = revcomp(seq)
                if "N" in seq:
                    continue
                sv = PlantedSV("INS", p, L, alt_seq=seq, origin="dispersed", info={"SRC": src})
            else:
                sv = PlantedSV("INS", p, L, alt_seq=_random_seq(r, L))
        svs.append(sv)
        taken.append(span)

    for sv in svs:
        if r.random() < spec.het_frac:
            sv.haps = (1, 0) if r.random() < 0.5 else (0, 1)
        else:
            sv.haps = (1, 1)
    svs.sort(key=lambda s: s.pos)
    return svs


def _background(r, ref_arr: np.ndarray, rate: float, protected):
    """Pick SNV positions/alt bases; protected = SV spans (skip to keep truth anchors exact)."""
    W = len(ref_arr)
    n = r.binomial(W, rate)
    pos = np.unique(r.integers(1, W - 1, size=n))
    keep = np.ones(len(pos), bool)
    for s, e in protected:
        keep &= ~((pos >= s - 2) & (pos <= e + 1))
    pos = pos[keep]
    shift = r.integers(1, 4, size=len(pos))
    idx = np.searchsorted(BASES, ref_arr[pos])
    valid = np.isin(ref_arr[pos], BASES)
    alt = BASES[(idx.clip(0, 3) + shift) % 4]
    return pos[valid], alt[valid]


def build_haplotypes(r: np.random.Generator, ref: str, svs: list[PlantedSV], spec: TaskSpec):
    """Return (hap0, hap1) sequences with SVs and background SNVs / small indels applied."""
    ref_u = ref.upper()
    arr = np.frombuffer(ref_u.encode(), dtype=np.uint8).copy()
    protected = [sv.ref_span for sv in svs]
    shared_pos, shared_alt = _background(r, arr, spec.snv_rate * 0.6, protected)
    haps = []
    for h in range(2):
        a = arr.copy()
        a[shared_pos] = shared_alt
        own_pos, own_alt = _background(r, arr, spec.snv_rate * 0.4, protected)
        a[own_pos] = own_alt
        seq = a.tobytes().decode()
        edits = [(sv.pos, sv) for sv in svs if sv.haps[h]]
        n_ind = r.binomial(len(ref), spec.indel_rate)
        for p in r.integers(spec.window_pad, len(ref) - spec.window_pad, size=n_ind):
            p = int(p)
            if any(s - 50 <= p <= e + 50 for s, e in protected):
                continue
            edits.append((p, ("indel", int(r.integers(1, 11)) * (1 if r.random() < 0.5 else -1))))
        edits.sort(key=lambda x: x[0], reverse=True)
        parts = seq
        for p, ed in edits:
            if isinstance(ed, tuple):
                k = ed[1]
                if k > 0:
                    parts = parts[:p] + _random_seq(r, k) + parts[p:]
                else:
                    parts = parts[:p] + parts[p - k:]
                continue
            sv = ed
            if sv.svtype == "DEL":
                parts = parts[:sv.pos] + parts[sv.pos + sv.length:]
            elif sv.svtype in ("INS", "DUP"):
                parts = parts[:sv.pos] + sv.alt_seq.upper() + parts[sv.pos:]
            elif sv.svtype == "INV":
                parts = parts[:sv.pos] + revcomp(parts[sv.pos:sv.pos + sv.length]) + parts[sv.pos + sv.length:]
        haps.append(parts)
    return haps[0], haps[1]


VCF_HEADER_INFO = [
    '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">',
    '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length of SV (negative for deletions)">',
    '##INFO=<ID=END,Number=1,Type=Integer,Description="End position (inclusive, 1-based)">',
    '##INFO=<ID=ORIGIN,Number=1,Type=String,Description="Planting origin: novel, clinvar, trx, dispersed, tandem_dup">',
    '##INFO=<ID=CLNVID,Number=1,Type=String,Description="Source ClinVar variation id">',
    '##INFO=<ID=WINDOW,Number=1,Type=String,Description="Evaluation window id">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
]


def sv_to_vcf_fields(sv: PlantedSV, ref: str, chrom: str, offset: int, window: str):
    """VCF record fields for a planted SV; offset = window start on the chromosome (0-based)."""
    p = sv.pos
    pos1 = offset + p           # 1-based POS of the anchor base ref[p-1]
    anchor = ref[p - 1].upper()
    info = {"SVTYPE": sv.svtype, "ORIGIN": sv.origin, "WINDOW": window}
    if sv.clinvar_id:
        info["CLNVID"] = sv.clinvar_id
    if sv.svtype == "DEL":
        r_, a_ = ref[p - 1:p + sv.length].upper(), anchor
        info["SVLEN"] = -sv.length
        info["END"] = offset + p + sv.length
    elif sv.svtype in ("INS", "DUP"):
        r_, a_ = anchor, anchor + sv.alt_seq.upper()
        info["SVLEN"] = len(sv.alt_seq)
        info["END"] = pos1
    else:
        r_, a_ = anchor, "<INV>"
        info["SVLEN"] = sv.length
        info["END"] = offset + p + sv.length
    return chrom, pos1, r_, a_, info, sv.gt
