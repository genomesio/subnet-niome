"""Deterministic SV candidate discovery from a task's public BAM.

DeepVariant proposes a candidate only when a read's CIGAR spells out the allele. Short reads never
spell out large insertions, duplications or inversions, so without this stage those SVs get no
candidate and no model weights can call them. ``discover`` reads only the public reads and the
reference (never truth) and emits explicit-allele candidates, which ``make_examples
--variant_caller vcf_candidate_importer`` turns into ordinary pileup examples for the model to
genotype -- including rejecting the false ones (genotype 0/0).

Evidence, all from primary alignments with MAPQ >= MIN_MAPQ:

* CIGAR events: D / I operations >= ``min_len`` (what DeepVariant itself sees).
* Split reads (one ``SA`` piece, same chromosome): same strand -> deletion (gap) or tandem
  duplication (overlap); opposite strand -> inversion. Two split clusters that share one breakpoint
  are an inserted copy of the sequence between their other ends (a dispersed duplication).
* Soft-clip clusters without a split explanation -> local assembly (greedy k-mer walk over clipped
  and unmapped reads) from the flank to where the reference resumes: insertions of any length, and
  deletions / duplications without split reads. A walk that runs into a tandem repeat is sized by
  k-mer counting.
* Prior sites: ClinVar DEL / DUP / INV records inside the regions that discovery found nothing near
  (``prior_candidates``). Most are not present in a given genome; the model has to say so.

Thresholds are sensitive on purpose, so candidates include weak and false ones: telling them apart
is the model's job. Everything is integer arithmetic over a coordinate-sorted BAM and pinned
resources, so every validator and miner derive identical candidates.
"""
from __future__ import annotations

import collections
import os
import re
from dataclasses import dataclass, field

import pysam

MIN_MAPQ = 20
MIN_CLIP = 10
TOL = 20                 # breakpoint clustering tolerance (bp)
MIN_SPLIT = 2            # split reads per breakpoint cluster
MIN_CLIPS = 2            # clipped reads per insertion breakpoint
MIN_CIGAR = 1            # reads per CIGAR event
# Thresholds are deliberately sensitive: weak clusters become candidates and the model, not the
# discovery stage, decides whether they are real (genotype 0/0 otherwise).
K = 31                   # assembly k-mer
MIN_KMER = 2             # k-mer count to extend
MAX_INS = 25_000
MAX_SV = 25_000          # larger candidates (e.g. far-apart split pieces merged into one CIGAR gap) are
                         # dropped: they are not SVs this task plants and make_examples spends minutes on each
BIN = 100                # depth bins (read starts)
PRIOR_SIZES = (50, 20_000)   # ClinVar prior candidates: DEL / DUP / INV records of this size
PRIOR_PAD = 2_000            # ... starting at least this far inside a region
PRIOR_NEAR = 500             # ... dropped when a discovered candidate of the same class is this close
PRIOR_PER_REGION = 6         # ... at most this many per region (the first by position)
MAX_PERIOD = 60          # longest tandem-repeat motif sized by k-mer counting
TRX_FLANK = 1000         # locus reads / reference counted for a repeat expansion
HOM_CLIPS = 2.4          # clipped reads at a breakpoint > HOM_CLIPS * per-haplotype k-mer depth => 2 haplotypes
CIG = re.compile(r"(\d+)([MIDNSHP=X])")
_RC = str.maketrans("ACGTN", "TGCAN")


def revcomp(s: str) -> str:
    return s.translate(_RC)[::-1]


@dataclass(order=True)
class Candidate:
    chrom: str
    pos: int             # 1-based VCF POS (anchor base)
    ref: str
    alt: str
    kind: str = field(compare=False)   # DEL INS DUP INV
    source: str = field(compare=False)  # cigar split copy asm
    support: int = field(compare=False, default=0)

    @property
    def svtype(self):
        return self.kind

    @property
    def size(self):
        if len(self.ref) == len(self.alt):
            return len(self.ref) - 1
        return abs(len(self.alt) - len(self.ref))

    @property
    def end(self):
        return self.pos + len(self.ref) - 1


# ---- read evidence --------------------------------------------------------------------------------

def _ops(cig: str):
    return [("MIDNSHP=X".index(o), int(n)) for n, o in CIG.findall(cig)]


def _clips(ops):
    lead = ops[0][1] if ops and ops[0][0] in (4, 5) else 0
    trail = ops[-1][1] if len(ops) > 1 and ops[-1][0] in (4, 5) else 0
    return lead, trail


def _rlen(ops):
    return sum(n for op, n in ops if op in (0, 2, 3, 7, 8))


def split_junction(a: pysam.AlignedSegment):
    """(kind, a, b) breakpoint pair from a primary read with one same-chromosome SA piece, else None.
    kind: DEL (gap a..b), DUP (tandem copy of a..b), INV (inverted orientation, a < b)."""
    if not a.has_tag("SA"):
        return None
    sa = [e for e in a.get_tag("SA").rstrip(";").split(";") if e]
    if len(sa) != 1:
        return None
    f = sa[0].split(",")
    if len(f) < 5 or f[0] != a.reference_name or int(f[4]) < MIN_MAPQ:
        return None
    s_ops = _ops(f[3])
    s_start = int(f[1]) - 1
    s_end = s_start + _rlen(s_ops)
    s_rev = f[2] == "-"
    p_lead, p_trail = _clips(a.cigartuples)
    s_lead, s_trail = _clips(s_ops)
    # junction side of each piece: the side whose clip holds the other piece
    pj_end = p_trail > p_lead
    sj_end = s_trail > s_lead
    pj = a.reference_end if pj_end else a.reference_start
    sj = s_end if sj_end else s_start
    if s_rev == a.is_reverse:
        if pj_end == sj_end:
            return None
        first_end, second_start = (pj, sj) if pj_end else (sj, pj)
        if second_start > first_end:
            return ("DEL", first_end, second_start)
        if second_start < first_end:
            return ("DUP", second_start, first_end)
        return None
    if pj_end != sj_end:
        return None
    lo, hi = sorted((pj, sj))
    return ("INV", lo, hi) if hi > lo else None


@dataclass
class Evidence:
    cig_del: list = field(default_factory=list)      # (chrom, start0, end0)
    cig_ins: list = field(default_factory=list)      # (chrom, pos0, seq)
    split: list = field(default_factory=list)        # (chrom, kind, a, b)
    clip_r: list = field(default_factory=list)       # (chrom, pos0) reads clipped on the right at pos0
    clip_l: list = field(default_factory=list)       # (chrom, pos0) reads clipped on the left at pos0
    pool: list = field(default_factory=list)         # sequences for insertion assembly
    unmapped: list = field(default_factory=list)     # unmapped read sequences (also in pool)
    n_reads: int = 0                                 # primary MAPQ-passing reads (depth calibration)
    starts: dict = field(default_factory=lambda: collections.defaultdict(collections.Counter))
    region_spans: list = field(default_factory=list)
    read_len: int = 0


def collect(bam_path: str, regions, min_len: int) -> Evidence:
    """One pass over the regions (plus the unplaced unmapped reads at the end of the BAM)."""
    ev = Evidence(region_spans=[(s, e) for _, s, e in regions])
    seen = set()
    with pysam.AlignmentFile(bam_path) as bam:
        it = [bam.fetch(c, s, e) for c, s, e in regions] + [bam.fetch(until_eof=True)]
        for k, src in enumerate(it):
            unmapped_only = k == len(regions)
            for a in src:
                if a.is_secondary or a.is_supplementary or a.is_duplicate:
                    continue
                if a.is_unmapped:
                    key = (a.query_name, a.is_read1)
                    if key not in seen and a.query_sequence:
                        seen.add(key)
                        ev.pool.append(a.query_sequence)
                        ev.unmapped.append(a.query_sequence)
                    continue
                if unmapped_only:
                    continue
                key = (a.query_name, a.is_read1)
                if key in seen:
                    continue
                seen.add(key)
                if a.mapping_quality < MIN_MAPQ:
                    continue
                c = a.reference_name
                ev.n_reads += 1
                ev.read_len = max(ev.read_len, a.infer_read_length() or 0)
                ev.starts[c][a.reference_start // BIN] += 1
                pos = a.reference_start
                qpos = 0
                for op, n in a.cigartuples:
                    if op == 2 and n >= min_len:
                        ev.cig_del.append((c, pos, pos + n))
                    elif op == 1 and n >= min_len:
                        ev.cig_ins.append((c, pos, a.query_sequence[qpos:qpos + n]))
                    if op in (0, 2, 3, 7, 8):
                        pos += n
                    if op in (0, 1, 4, 7, 8):
                        qpos += n
                j = split_junction(a)
                if j:
                    ev.split.append((c, *j))
                lead, trail = _clips(a.cigartuples)
                if lead >= MIN_CLIP or trail >= MIN_CLIP:
                    ev.pool.append(a.query_sequence)
                    if lead >= MIN_CLIP and a.cigartuples[0][0] == 4:
                        ev.clip_l.append((c, a.reference_start))
                    if trail >= MIN_CLIP and a.cigartuples[-1][0] == 4:
                        ev.clip_r.append((c, a.reference_end))
    return ev


# ---- clustering ----------------------------------------------------------------------------------

def _cluster_pairs(items, tol=TOL):
    """items: (key, a, b) -> [(key, a, b, n)] modal breakpoints of greedy (a, b) clusters."""
    by = collections.defaultdict(list)
    for key, a, b in items:
        by[key].append((a, b))
    out = []
    for key in sorted(by):
        pts = sorted(by[key])
        used = [False] * len(pts)
        for i, (a, b) in enumerate(pts):
            if used[i]:
                continue
            mem = []
            for j in range(i, len(pts)):
                if pts[j][0] - a > tol:
                    break
                if not used[j] and abs(pts[j][1] - b) <= tol:
                    used[j] = True
                    mem.append(pts[j])
            ma, mb = collections.Counter(mem).most_common(1)[0][0] if len(mem) > 1 else mem[0]
            out.append((key, ma, mb, len(mem)))
    return out


def _cluster_points(items, tol=TOL):
    """items: (chrom, pos) -> [(chrom, modal pos, n)]."""
    by = collections.defaultdict(list)
    for c, p in items:
        by[c].append(p)
    out = []
    for c in sorted(by):
        pts = sorted(by[c])
        i = 0
        while i < len(pts):
            j = i
            while j + 1 < len(pts) and pts[j + 1] - pts[j] <= tol:
                j += 1
            grp = pts[i:j + 1]
            out.append((c, collections.Counter(grp).most_common(1)[0][0], len(grp)))
            i = j + 1
    return out


# ---- insertion assembly --------------------------------------------------------------------------

def kmer_table(seqs, k=K):
    t = collections.Counter()
    for s in seqs:
        s = s.upper()
        for x in (s, revcomp(s)):
            for i in range(len(x) - k + 1):
                km = x[i:i + k]
                if "N" not in km:
                    t[km] += 1
    return t


def walk(table, start: str, forward: bool, k=K, max_len=MAX_INS):
    """Greedy k-mer walks from ``start`` (forward: appending bases; else prepending), one per viable
    first base. Yields lists of walked bases (in reference orientation order of generation) and stops
    each walk at an ambiguous branch, a loop or a dead end; the caller checks every prefix for a
    rejoin with the reference."""
    def nxt(cur):
        return [(table.get(cur[1:] + b if forward else b + cur[:-1], 0), b) for b in "ACGT"]
    for c0, b0 in sorted(nxt(start), reverse=True):
        if c0 < MIN_KMER:
            continue
        cur = start[1:] + b0 if forward else b0 + start[:-1]
        bases, seen = [b0], {start, cur}
        yield bases, cur
        while len(bases) <= max_len + k:
            opts = sorted(nxt(cur), reverse=True)
            if opts[0][0] < MIN_KMER or (opts[1][0] >= MIN_KMER and opts[1][0] * 2 > opts[0][0]):
                break
            cur = cur[1:] + opts[0][1] if forward else opts[0][1] + cur[:-1]
            if cur in seen:
                break
            seen.add(cur)
            bases.append(opts[0][1])
            yield bases, cur


def assemble_junction(table, fetch, c, x, forward, min_len, k=K, back=1000, ahead=3000):
    """Event at a clipped breakpoint ``x`` (forward: reads clipped on the right at x, walk right from
    the left flank; else reads clipped on the left at x, walk left from the right flank) as
    (pos, REF, ALT) of the first walk that rejoins the reference with a length change >= min_len."""
    lo = max(1, x - (back if forward else ahead))
    hi = x + (ahead if forward else back)
    region = fetch(c, lo, hi + k)
    where = collections.defaultdict(list)
    for i in range(len(region) - k + 1):
        where[region[i:i + k]].append(lo + i)
    start = fetch(c, x - k, x) if forward else fetch(c, x, x + k)
    best = None
    for bases, cur in walk(table, start, forward):
        if len(bases) < k or cur not in where:
            continue
        seq = "".join(bases[:-k]) if forward else "".join(reversed(bases))[k:]
        for j in sorted(where[cur], key=lambda q: abs(q - x)):
            if forward:          # haplotype = ref[:x] + seq + ref[j:]
                pos, r_, a_ = (x, fetch(c, x - 1, j), fetch(c, x - 1, x) + seq) if j >= x else \
                    (j, fetch(c, j - 1, j), fetch(c, j - 1, x) + seq)
            else:                # haplotype = ref[:jj] + seq + ref[x:]
                jj = j + k
                pos, r_, a_ = (jj, fetch(c, jj - 1, x), fetch(c, jj - 1, jj) + seq) if jj <= x else \
                    (x, fetch(c, x - 1, x), fetch(c, x - 1, jj) + seq)
            if abs(len(a_) - len(r_)) >= min_len:
                best = (pos, r_, a_)
            break
        if best:
            return best
    return None


def find_cycle(table, start: str, forward: bool, k=K, max_period=MAX_PERIOD, steps=400):
    """Motif of a tandem repeat the greedy walk from ``start`` runs into, else None: the walk revisits
    a k-mer after ``period`` <= max_period steps."""
    def nxt(cur):
        return sorted(((table.get(cur[1:] + b if forward else b + cur[:-1], 0), b) for b in "ACGT"), reverse=True)
    for c0, b0 in nxt(start):
        if c0 < MIN_KMER:
            continue
        cur = start[1:] + b0 if forward else b0 + start[:-1]
        at, bases = {cur: 0}, [b0]
        for i in range(1, steps):
            o = nxt(cur)[0]
            if o[0] < MIN_KMER:
                break
            cur = cur[1:] + o[1] if forward else o[1] + cur[:-1]
            bases.append(o[1])
            if cur in at:
                period = i - at[cur]
                if period > max_period:
                    break
                motif = "".join(bases[-period:]) if forward else "".join(reversed(bases[-period:]))
                return motif
            at[cur] = i
    return None


def expansion_size(motif: str, reads, ref_region: str, x: int, per_hap: float, n_hap: int, k=K):
    """Inserted length of a tandem expansion of ``motif`` at offset ``x`` of ``ref_region``: repeat
    k-mer occurrences in the locus reads, over the per-haplotype k-mer depth, minus what the reference
    copies explain (an L-long repeat stretch holds L - k + 1 repeat k-mers)."""
    P = len(motif)
    unit = motif * (k // P + 2)
    kms = {unit[i:i + k] for i in range(P)}
    kms |= {revcomp(x_) for x_ in kms}
    n = 0
    for s in reads:
        s = s.upper()
        n += sum(1 for i in range(len(s) - k + 1) if s[i:i + k] in kms)
    n_ref = sum(1 for i in range(len(ref_region) - k + 1) if ref_region[i:i + k] in kms)
    if n_ref:
        return int(round((n / per_hap - 2 * n_ref) / n_hap))
    lo, hi = x, x                            # short reference stretch with the motif's period at x
    while lo - 1 >= 0 and lo - 1 + P < len(ref_region) and ref_region[lo - 1] == ref_region[lo - 1 + P]:
        lo -= 1
    while hi < len(ref_region) and hi - P >= 0 and ref_region[hi] == ref_region[hi - P]:
        hi += 1
    run = min(k - 1, hi - lo + P)
    return int(round(n / per_hap / n_hap + k - 1 - run))


# ---- candidates ----------------------------------------------------------------------------------

def _near(x, pts, tol=TOL):
    return any(abs(x - p) <= tol for p in pts)


def discover(bam_path: str, fasta: pysam.FastaFile, regions, min_len: int = 30) -> list[Candidate]:
    regions = [(c, int(s), int(e)) for c, s, e in regions]
    ev = collect(bam_path, regions, min_len)
    ref = lambda c, s, e: fasta.fetch(c, s, e).upper()  # noqa: E731
    out: list[Candidate] = []

    # CIGAR deletions / insertions
    for c, a, b, n in _cluster_pairs([(c, s, e) for c, s, e in ev.cig_del], tol=10):
        if n >= MIN_CIGAR:
            out.append(Candidate(c, a, ref(c, a - 1, b), ref(c, a - 1, a), "DEL", "cigar", n))
    ins = collections.defaultdict(list)
    for c, p, s in ev.cig_ins:
        ins[c].append((p, s))
    for c in sorted(ins):
        pts = sorted(ins[c])
        i = 0
        while i < len(pts):
            j = i
            while j + 1 < len(pts) and pts[j + 1][0] - pts[j][0] <= 10:
                j += 1
            grp = pts[i:j + 1]
            if len(grp) >= MIN_CIGAR:
                (p, s), _ = collections.Counter(grp).most_common(1)[0]
                out.append(Candidate(c, p, ref(c, p - 1, p), ref(c, p - 1, p) + s.upper(), "INS", "cigar", len(grp)))
            i = j + 1

    # split-read breakpoints
    splits = [s for s in _cluster_pairs([((c, k), a, b) for c, k, a, b in ev.split]) if s[3] >= MIN_SPLIT]
    used = set()
    ends = collections.defaultdict(list)          # chrom -> (endpoint, other, idx, kind)
    for i, ((c, kind), a, b, n) in enumerate(splits):
        ends[c].append((a, b, i, kind))
        ends[c].append((b, a, i, kind))
    for c in sorted(ends):                         # inserted copies: two clusters sharing one end
        es = sorted(ends[c])
        for x in range(len(es)):
            for y in range(x + 1, len(es)):
                p1, o1, i1, k1 = es[x]
                p2, o2, i2, k2 = es[y]
                if p2 - p1 > TOL:
                    break
                if i1 == i2 or i1 in used or i2 in used or abs(o1 - o2) < min_len:
                    continue
                if (k1 == "INV") != (k2 == "INV"):
                    continue
                p = (p1 + p2) // 2
                s0, s1 = sorted((o1, o2))
                if s1 - s0 > MAX_INS:
                    continue
                seq = ref(c, s0, s1)
                if k1 == "INV":
                    seq = revcomp(seq)
                used.update((i1, i2))
                out.append(Candidate(c, p, ref(c, p - 1, p), ref(c, p - 1, p) + seq, "INS", "copy",
                                     splits[i1][3] + splits[i2][3]))
    for i, ((c, kind), a, b, n) in enumerate(splits):
        if i in used or b - a < min_len or b - a > MAX_INS:
            continue
        if kind == "DEL":
            out.append(Candidate(c, a, ref(c, a - 1, b), ref(c, a - 1, a), "DEL", "split", n))
        elif kind == "DUP":
            out.append(Candidate(c, a, ref(c, a - 1, a), ref(c, a - 1, b), "DUP", "split", n))
        else:
            span = ref(c, a - 1, b)
            out.append(Candidate(c, a, span, span[0] + revcomp(span[1:]), "INV", "split", n))

    # clip clusters -> local assembly (insertions, and deletions / duplications without split reads)
    explained = collections.defaultdict(list)
    for (c, _), a, b, _ in splits:
        explained[c] += [a, b]
    for cd in out:
        explained[cd.chrom] += [cd.pos, cd.end]
    table = None
    for forward, pts in ((True, ev.clip_r), (False, ev.clip_l)):
        for c, x, n in _cluster_points(pts):
            if n < MIN_CLIPS or _near(x, explained[c], 50):
                continue
            if table is None:
                table = kmer_table(ev.pool)
            res = assemble_junction(table, ref, c, x, forward, min_len)
            if not res:
                res = repeat_expansion(bam_path, ev, table, ref, c, x, forward, min_len)
            if not res:
                continue
            p, r_, a_ = res
            kind = "INS" if len(a_) > len(r_) else "DEL"
            out.append(Candidate(c, p, r_, a_, kind, "asm", n))
            explained[c] += [p, p + len(r_) - 1]
    return dedupe(out, regions)


def repeat_expansion(bam_path, ev, table, fetch, c, x, forward, min_len):
    """(pos, REF, ALT) of a tandem-repeat expansion at clipped breakpoint ``x`` (sized by k-mer
    counting, see ``expansion_size``), else None."""
    start = fetch(c, x - K, x) if forward else fetch(c, x, x + K)
    motif = find_cycle(table, start, forward)
    if not motif:
        return None
    reg_len = sum(e - s for s, e in ev.region_spans)
    rl = ev.read_len or 150
    per_hap = ev.n_reads / max(1, reg_len) / 2 * (rl - K + 1)
    n_clips = sum(1 for cc, p in ev.clip_r + ev.clip_l if cc == c and abs(p - x) <= TOL)
    n_hap = 2 if n_clips > HOM_CLIPS * per_hap else 1
    reads = list(ev.unmapped)
    with pysam.AlignmentFile(bam_path) as bam:
        for a in bam.fetch(c, max(0, x - TRX_FLANK), x + TRX_FLANK):
            if not (a.is_secondary or a.is_supplementary or a.is_unmapped) and a.query_sequence:
                reads.append(a.query_sequence)
    lo = max(0, x - TRX_FLANK - rl)
    L = expansion_size(motif, reads, fetch(c, lo, x + TRX_FLANK + rl), x - lo, per_hap, n_hap)
    if L < min_len or L > MAX_INS:
        return None
    seq = (motif * (L // len(motif) + 1))[:L]
    return x, fetch(c, x - 1, x), fetch(c, x - 1, x) + seq


def dedupe(cands, regions):
    """One candidate per event: same type class within TOL*2 bp and size ratio >= 0.7 keeps the
    best-supported (CIGAR evidence first, since its reads carry the allele). At most one candidate per
    start position (v4): DeepVariant's postprocess groups call outputs by start, so two biallelic
    records sharing a POS (e.g. a DEL and an INS on one anchor base) abort postprocess_variants with
    "call_variants_outputs did not pass sanity check". Drops candidates outside the regions or larger
    than MAX_SV, and sorts."""
    rank = {"cigar": 0, "asm": 1, "copy": 1, "split": 2, "prior": 3}
    inreg = lambda c: any(c.chrom == rc and rs <= c.pos <= re_ for rc, rs, re_ in regions)  # noqa: E731
    cl = lambda k: "INS" if k in ("INS", "DUP") else k  # noqa: E731
    keep: list[Candidate] = []
    starts: set = set()
    cands = [c for c in cands if c.size <= MAX_SV]
    for c in sorted(filter(inreg, cands), key=lambda c: (rank[c.source], -c.support, c.chrom, c.pos)):
        if (c.chrom, c.pos) in starts:
            continue
        if any(k.chrom == c.chrom and cl(k.kind) == cl(c.kind) and abs(k.pos - c.pos) <= 2 * TOL
               and min(k.size, c.size) / max(k.size, c.size) >= 0.7 for k in keep):
            continue
        keep.append(c)
        starts.add((c.chrom, c.pos))
    return sorted(keep)


# ---- VCF ------------------------------------------------------------------------------------------

def write_candidates(path: str, cands, fasta: pysam.FastaFile, gts=None) -> str:
    """bgzipped + indexed explicit-allele VCF; ``gts`` (one per candidate) writes labels."""
    order = {c: i for i, c in enumerate(fasta.references)}
    rows = sorted(zip(cands, gts or [None] * len(cands)), key=lambda x: (order[x[0].chrom], x[0].pos, x[0].alt))
    tmp = path[:-3] if path.endswith(".gz") else path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="candidate type">\n')
        fh.write('##INFO=<ID=SRC,Number=1,Type=String,Description="discovery evidence">\n')
        fh.write('##INFO=<ID=SUPPORT,Number=1,Type=Integer,Description="supporting reads">\n')
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        for c in fasta.references:
            fh.write(f"##contig=<ID={c},length={fasta.get_reference_length(c)}>\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for c, g in rows:
            fh.write(f"{c.chrom}\t{c.pos}\t.\t{c.ref}\t{c.alt}\t.\tPASS\t"
                     f"SVTYPE={c.kind};SRC={c.source};SUPPORT={c.support}\tGT\t{g or './.'}\n")
    pysam.tabix_compress(tmp, path, force=True)
    pysam.tabix_index(path, preset="vcf", force=True)
    os.remove(tmp)
    return path


def prior_candidates(clinvar, fasta: pysam.FastaFile, regions, found) -> list[Candidate]:
    """Explicit-allele candidates at ClinVar DEL / DUP / INV records (``windows.load_clinvar`` rows)
    of PRIOR_SIZES inside the regions, one per locus, skipping loci where ``found`` already has a
    candidate of the same class (within PRIOR_NEAR bp, size ratio >= 0.7)."""
    cl = lambda k: "INS" if k in ("INS", "DUP") else k  # noqa: E731
    near = lambda c, ty, p, L, pool: any(  # noqa: E731
        k.chrom == c and cl(k.kind) == cl(ty) and abs(k.pos - p) <= PRIOR_NEAR
        and min(k.size, L) / max(k.size, L) >= 0.7 for k in pool)
    regions = [(c, int(s), int(e)) for c, s, e in regions]
    out: list[Candidate] = []
    per: dict[int, int] = {}
    for c, s, e, ty, *_ in sorted(clinvar, key=lambda r: (r[0], r[1], r[2])):
        L = e - s
        if ty not in ("DEL", "DUP", "INV") or not (PRIOR_SIZES[0] <= L <= PRIOR_SIZES[1]):
            continue
        if not any(c == rc and rs + PRIOR_PAD <= s and e <= re_ - PRIOR_PAD for rc, rs, re_ in regions):
            continue
        p = s                           # 1-based POS of the anchor (0-based s - 1); event = ref[s:e]
        reg = next(i for i, (rc, rs, re_) in enumerate(regions) if c == rc and rs + PRIOR_PAD <= s and e <= re_ - PRIOR_PAD)
        if per.get(reg, 0) >= PRIOR_PER_REGION or near(c, ty, p, L, found) or near(c, ty, p, L, out):
            continue
        span = fasta.fetch(c, s - 1, e).upper()     # anchor + affected bases
        if "N" in span:
            continue
        if ty == "DEL":
            out.append(Candidate(c, p, span, span[0], "DEL", "prior"))
        elif ty == "DUP":
            out.append(Candidate(c, p, span[0], span, "DUP", "prior"))
        else:
            out.append(Candidate(c, p, span, span[0] + revcomp(span[1:]), "INV", "prior"))
        per[reg] = per.get(reg, 0) + 1
    return out


def discover_task(bam_path: str, fasta_path: str, regions_bed: str, out_vcf: str, min_len: int = 30,
                  clinvar_path: str | None = None) -> int:
    """Discover candidates in a task's ``regions_bed`` (plus ClinVar prior sites from the pinned
    ``clinvar_path``, default ``Paths.clinvar_sv``) and write ``out_vcf``. Returns the count."""
    from ....config import Paths
    from .windows import load_clinvar
    regions = [tuple(line.split()[:3]) for line in open(regions_bed) if line.strip() and not line.startswith("#")]
    clinvar_path = clinvar_path or Paths().clinvar_sv
    with pysam.FastaFile(fasta_path) as fasta:
        cands = discover(bam_path, fasta, regions, min_len=min_len)
        if clinvar_path and os.path.exists(clinvar_path):
            clinvar = load_clinvar(clinvar_path, {c for c, _, _ in regions})
            cands = sorted(cands + prior_candidates(clinvar, fasta, regions, cands))
        write_candidates(out_vcf, cands, fasta)
    return len(cands)


def label_candidates(cand_vcf: str, truth_vcf: str, confident_bed: str, out_vcf: str, params=None) -> dict:
    """Training labels for discovered candidates: a candidate the scorer would match to a truth SV
    (``scoring.matcher.match``, one candidate per truth SV) gets that SV's genotype, every other
    candidate 0/0. Truth SVs without a candidate get no example -- exactly what calling mode sees."""
    from ....intervals import Intervals
    from ..scoring.matcher import match
    from ..scoring.vcfio import load_vcf
    truth = load_vcf(truth_vcf)
    cands = load_vcf(cand_vcf)
    m = match(truth, cands, params, Intervals.read_bed(confident_bed))
    with pysam.VariantFile(truth_vcf) as vf:
        tgt = [r.samples[0]["GT"] if len(r.samples) else None for r in vf]
    gt = {}
    for b, c, _ in m.tp_base:
        g = tgt[truth[b].rid]
        gt[cands[c].rid] = "/".join("." if a is None else str(min(a, 1)) for a in g) if g else "0/1"
    tmp = out_vcf[:-3]
    with pysam.VariantFile(cand_vcf) as vin, open(tmp, "w") as fh:
        fh.write(str(vin.header))
        for i, r in enumerate(vin):
            f = str(r).rstrip("\n").split("\t")
            f[9] = gt.get(i, "0/0")
            fh.write("\t".join(f) + "\n")
    pysam.tabix_compress(tmp, out_vcf, force=True)
    pysam.tabix_index(out_vcf, preset="vcf", force=True)
    os.remove(tmp)
    n_pos = len(gt)
    return {"candidates": len(cands), "labeled_variant": n_pos, "labeled_ref": len(cands) - n_pos,
            "truth": len(truth), "truth_without_candidate": len(truth) - n_pos}
