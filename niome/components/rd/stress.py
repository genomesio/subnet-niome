"""Stress sites: variants planted where read callers are known to be weak, independent of any disease.

Sites come only from published hard-region lists (GIAB genome stratifications v3.3, GRCh38), never from where a
caller failed on our own evaluation data, so no caller's error pattern decides what is scored.

Contexts (one stratum each in the score):
  homopolymer      a single-base run of 7 to 20 bp; the variant lengthens or shortens it by one base
  str              a perfect di-, tri- or tetranucleotide repeat of up to 40 bp; the variant adds or removes one unit
  segdup           segmental duplication (>= 1 kb, >= 90% identity elsewhere in the genome); an SNV
  low_mappability  sequence a 250 bp read cannot place uniquely; an SNV

One generator for training and eval (protocol 6): every round draws ``per_context`` windows per context from the
pinned GIAB lists with its seed (``pick``). The validator uses the chain seed; miners build training tasks with any
seed of their own. No window coordinates ship with the package. A round's windows are unknown until its seed block
and change every round. ``pick`` keeps every window clear of the avoid buffers (1 Mb around the panel, homolog and
the round's control regions; full interval overlap), and a tract inside the list of an earlier context (fixed
``CONTEXTS`` order) is skipped by the later ones, so each window has exactly one context label.
Each round then places every window around its tract (``place``): the tract lies at a seeded position of a
``window_bp`` window, never at its centre, so the planted site cannot be read off the regions given to the
caller. A call at an unplanted stress tract counts against its context (evaluate.py).

Homopolymer and tandem-repeat windows are kept only where people in 1000 Genomes carry a one-unit indel, drawn by
allele frequency, and the planted indel follows that indel's direction (PopulationIndels). The variants one real
carrier of that indel has within 50 bp are planted with it on the same haplotype, as members of the same stress
unit: a real indel rarely sits alone. Genotype calls are unphased, so a variant is copied only when it is certainly
on the indel's haplotype (the carrier is homozygous for the indel or for the variant).
"""
from __future__ import annotations

import gzip
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pysam

from .common import log, remote_index, retry, rng_for

BASES = "ACGT"
AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
SLOP = 5  # the GIAB repeat files add 5 bp on each side
CONTEXTS = ("homopolymer", "low_mappability", "segdup", "str")

GIAB_BASE = "https://giab.s3.amazonaws.com/release/genome-stratifications/v3.3/GRCh38@all/"
CONTEXT_FILES = {
    "homopolymer": ["LowComplexity/GRCh38_SimpleRepeat_homopolymer_7to11_slop5.bed.gz",
                    "LowComplexity/GRCh38_SimpleRepeat_homopolymer_ge12_slop5.bed.gz"],
    "str": ["LowComplexity/GRCh38_SimpleRepeat_diTR_10to49_slop5.bed.gz",
            "LowComplexity/GRCh38_SimpleRepeat_triTR_14to49_slop5.bed.gz",
            "LowComplexity/GRCh38_SimpleRepeat_quadTR_19to49_slop5.bed.gz"],
    "segdup": ["SegmentalDuplications/GRCh38_segdups.bed.gz"],
    "low_mappability": ["Mappability/GRCh38_nonunique_l250_m0_e0.bed.gz"],
}


def giab_files() -> list[str]:
    return [f for fs in CONTEXT_FILES.values() for f in fs]


def _read_bed(path: Path):
    with gzip.open(path, "rt") as fh:
        for l in fh:
            f = l.split("\t")
            if f[0] in AUTOSOMES:
                yield f[0], int(f[1]), int(f[2])


def _repeat_unit(seq: str, kmax: int = 4):
    """Smallest unit k (1..kmax) of which seq is a perfect repeat (a partial last unit allowed) with at least
    two full copies, or None."""
    for k in range(1, kmax + 1):
        u = seq[:k]
        if len(seq) >= 2 * k and (u * (len(seq) // k + 1))[:len(seq)] == seq:
            return u
    return None


def _feature(context, fa, chrom, s, e, r):
    """Validate a BED interval and return (feature_start, feature_end, unit) 1-based inclusive, or None."""
    if context in ("homopolymer", "str"):
        s0, e0 = s + SLOP, e - SLOP
        seq = fa.fetch(chrom, s0, e0).upper()
        if not seq or "N" in seq:
            return None
        u = _repeat_unit(seq)
        if u is None:
            return None
        if context == "homopolymer" and not (len(u) == 1 and 7 <= len(seq) <= 20):
            return None
        if context == "str" and not (2 <= len(u) <= 4 and len(seq) <= 40):
            return None
        left, right = fa.fetch(chrom, s0 - 1, s0).upper(), fa.fetch(chrom, e0, e0 + 1).upper()
        if context == "homopolymer" and u in (left, right):
            return None  # not the whole run
        return s0 + 1, e0, u
    # SNV contexts: a 200 bp stretch inside the interval
    if e - s < 400:
        return None
    a = r.randint(s + 100, e - 300)
    seq = fa.fetch(chrom, a, a + 200).upper()
    if "N" in seq or len(set(seq)) < 3:
        return None
    return a + 1, a + 200, ""


def _drop(handles: dict, key):
    """Forget a remote handle; closing a connection that was cut off can itself fail."""
    vf = handles.pop(key, None)
    if vf is not None:
        try:
            vf.close()
        except Exception:  # noqa: BLE001
            pass


class PopulationIndels:
    """One-unit indels that people in 1000 Genomes carry at a repeat tract (high-coverage calls, PASS, remote
    tabix). Indel stress windows are kept only where such an indel exists, with probability equal to its summed
    allele frequency, and the planted change goes in the same direction."""

    WORKERS = 16

    def __init__(self, template: str, cache: Path):
        self.template = template
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.vf = {}
        self.memo = {}
        self._local = threading.local()
        self._lock = threading.Lock()

    def _index(self, chrom) -> str:
        """The remote file's tabix index, downloaded once into the cache (no chdir: threads share the process)."""
        with self._lock:
            return remote_index(self.template.format(chrom=chrom), self.cache)

    def _open(self, chrom, drop_samples):
        return pysam.VariantFile(self.template.format(chrom=chrom), index_filename=self._index(chrom),
                                 drop_samples=drop_samples)

    def prefetch(self, keys):
        """Look up many (chrom, fs, unit) in parallel; ``at`` then answers from memory. The answers do not depend
        on the order of lookups, so the picks stay deterministic."""
        todo = sorted({k for k in keys if k not in self.memo})
        if todo:
            with ThreadPoolExecutor(self.WORKERS) as ex:
                for k, v in zip(todo, ex.map(lambda k: self._at(*k), todo)):
                    self.memo[k] = v

    def at(self, chrom, fs, unit):
        """{+1: AF, -1: AF} of one-unit insertions / deletions anchored at fs - 1 (left-aligned), 1-based fs."""
        if (chrom, fs, unit) not in self.memo:
            self.memo[(chrom, fs, unit)] = self._at(chrom, fs, unit)
        return self.memo[(chrom, fs, unit)]

    def _at(self, chrom, fs, unit):
        handles = self._local.__dict__.setdefault("vf", {}) if threading.current_thread() is not threading.main_thread() \
            else self.vf

        def read():
            if chrom not in handles:
                handles[chrom] = self._open(chrom, True)
            out = {1: 0.0, -1: 0.0}
            try:
                recs = list(handles[chrom].fetch(chrom, fs - 2, fs - 1))
            except (OSError, ValueError):
                _drop(handles, chrom)          # a cut-off stream stays broken: reopen on the next attempt
                raise
            for rec in recs:
                if rec.pos != fs - 1 or "PASS" not in rec.filter.keys():
                    continue
                for i, alt in enumerate(rec.alts or ()):
                    ref, alt = rec.ref.upper(), alt.upper()
                    if ref[:1] != alt[:1] or min(len(ref), len(alt)) != 1:
                        continue
                    if (alt[1:] if len(alt) > len(ref) else ref[1:]) == unit:
                        out[1 if len(alt) > len(ref) else -1] += float(rec.info["AF"][i])
            return out
        return retry(read, f"population indels {chrom}:{fs}")

    def linked(self, chrom, fs, fe, unit, direction, r, flank=50):
        """The local haplotype of one real carrier: pick a 1000 Genomes person who carries the indel (by the
        window's seeded rng) and copy the variants that person has within `flank` bp (all placed on the indel's
        haplotype), except any that touch the edited bases themselves. The calls are unphased: a variant is copied only
        when it is certainly in cis with the indel, i.e. the carrier is homozygous for the indel or for the variant."""
        def read():
            with self._open(chrom, False) as vf:
                return [(rec.pos, rec.ref, rec.alts, rec.filter.keys(), {n: s.get("GT") for n, s in rec.samples.items()})
                        for rec in vf.fetch(chrom, max(0, fs - 1 - flank), fs + flank)]
        recs = [x for x in retry(read, f"linked variants {chrom}:{fs}") if "PASS" in x[3]]
        carriers, dose = [], {}
        for pos, ref, alts, _, gts in recs:
            for i, alt in enumerate(alts or ()):
                ref_u, alt_u = ref.upper(), alt.upper()
                if (pos == fs - 1 and ref_u[:1] == alt_u[:1] and min(len(ref_u), len(alt_u)) == 1
                        and (alt_u[1:] if len(alt_u) > len(ref_u) else ref_u[1:]) == unit
                        and (1 if len(alt_u) > len(ref_u) else -1) == direction):
                    carriers = sorted(n for n, gt in gts.items() if (i + 1) in (gt or ()))
                    dose = {n: sum(1 for x in (gts[n] or ()) if x == i + 1) for n in carriers}
        if not carriers:
            return []
        who = carriers[r.randrange(len(carriers))]
        hom_indel = dose[who] >= 2
        out = []
        for pos, ref, alts, _, gts in recs:
            if pos <= fs + len(unit) and pos + len(ref) - 1 >= fs - 1:
                continue  # the indel itself, or anything touching the edited bases
            gt = gts[who] or ()
            for i, alt in enumerate(alts or ()):
                k = sum(1 for x in gt if x == i + 1)
                if k == 0 or alt.startswith("<") or alt == "*" or abs(len(ref) - len(alt)) >= 50:
                    continue
                if not (hom_indel or k >= 2):
                    continue  # unphased het + het: it may sit on the other haplotype (trans), so its truth is unknown
                out.append({"pos": pos, "ref": ref.upper(), "alt": alt.upper(), "from": who})
        out.sort(key=lambda x: x["pos"])
        keep = []
        for x in out:   # no two copied variants may overlap
            if not keep or x["pos"] > keep[-1]["pos"] + len(keep[-1]["ref"]) - 1:
                keep.append(x)
        return keep


_BED_CACHE: dict = {}


def _intervals(giab_dir: Path, context: str):
    key = (str(giab_dir), context)
    if key not in _BED_CACHE:
        _BED_CACHE[key] = [iv for f in CONTEXT_FILES[context] for iv in _read_bed(giab_dir / os.path.basename(f))]
    return _BED_CACHE[key]


def pick(seed: str, st: dict, avoid, fa, giab_dir: Path, template: str, cache: Path) -> list[dict]:
    """``st["per_context"]`` windows per context drawn from the GIAB lists with the round seed (training and eval
    alike). ``avoid`` (pools.Avoid): buffers around the panel, homolog and control regions; an interval that
    overlaps a buffer anywhere is dropped. A tract inside the list of an earlier context (``CONTEXTS`` order) is
    skipped by the later ones, so the contexts never share a tract. Picked windows are 20 kb apart."""
    from .pools import IntervalIndex
    pop = PopulationIndels(template, cache) if st["sites"] == "population" else None
    windows, earlier = [], []
    for context in CONTEXTS:
        r = rng_for(seed, "stress-pick", context)
        ivs = [iv for iv in _intervals(giab_dir, context) if not avoid.hits(*iv)]
        r.shuffle(ivs)
        got = tried = 0
        indel = pop is not None and context in ("homopolymer", "str")
        for chrom, s, e, ft in _candidates(ivs, context, fa, r, pop if indel else None):
            if ft is None:
                continue
            fs, fe, unit = ft
            if any(w["chrom"] == chrom and abs(w["feature_start"] - fs) < 20000 for w in windows):
                continue
            if any(ix.overlaps(chrom, fs - 1, fe) for ix in earlier):
                continue  # the tract belongs to an earlier context
            extra = {}
            if indel:
                af = pop.at(chrom, fs, unit)
                tried += 1
                if r.random() >= min(1.0, af[1] + af[-1]):
                    continue
                direction = 1 if r.random() * (af[1] + af[-1]) < af[1] else -1
                extra = {"direction": direction, "population_af": round(af[direction], 4),
                         "linked": pop.linked(chrom, fs, fe, unit, direction, r)}
            windows.append({"name": f"STRESS_{context}_{got + 1:02d}", "context": context, "chrom": chrom,
                            "feature_start": fs, "feature_end": fe, "unit": unit, **extra})
            got += 1
            if got == st["per_context"]:
                break
        earlier.append(_index(giab_dir, context, IntervalIndex))
        log("stress", f"{context}: {got} windows" + (f" ({tried} repeat tracts checked against 1000 Genomes "
                                                     "indels)" if tried else ""))
    windows.sort(key=lambda w: (AUTOSOMES.index(w["chrom"]), w["feature_start"]))
    return windows


_INDEX_CACHE: dict = {}


def _index(giab_dir: Path, context: str, cls):
    key = (str(giab_dir), context)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = cls(_intervals(giab_dir, context))
    return _INDEX_CACHE[key]


def _candidates(ivs, context, fa, r, pop, batch: int = 64):
    """(chrom, s, e, feature or None) in shuffled order. For indel contexts (``pop`` given) the population
    lookups of the next ``batch`` tracts run in parallel first; ``_feature`` draws no random numbers there, so the
    sequence is the same as a one-by-one loop."""
    if pop is None:
        for chrom, s, e in ivs:
            yield chrom, s, e, _feature(context, fa, chrom, s, e, r)
        return
    for i in range(0, len(ivs), batch):
        part = [(chrom, s, e, _feature(context, fa, chrom, s, e, r)) for chrom, s, e in ivs[i:i + batch]]
        pop.prefetch([(c, ft[0], ft[2]) for c, _, _, ft in part if ft is not None])
        yield from part


def place(windows: list[dict], seed: str, st: dict) -> list[dict]:
    """Seeded window bounds around each tract: the tract starts ``a`` bp into a ``window_bp`` window, ``a``
    uniform over [min_edge_bp, window_bp - min_edge_bp - tract length] (never derived from the tract centre)."""
    out = []
    for w in windows:
        span = w["feature_end"] - w["feature_start"] + 1
        lo, hi = st["min_edge_bp"], max(st["min_edge_bp"], st["window_bp"] - st["min_edge_bp"] - span)
        a = rng_for(seed, "stress-place", w["chrom"], w["feature_start"]).randint(lo, hi)
        start = w["feature_start"] - a
        out.append(dict(w, start=start, end=start + st["window_bp"] - 1))
    return out


def base_variant_near(template: str, cache: Path, sample: str, chrom: str, start: int, end: int, pad: int = 20) -> bool:
    """Does the base genome carry its own variant (1000 Genomes high-coverage calls) within pad bp of [start, end]?
    Short-read calls are incomplete in hard regions, so QC also checks the control reads (E5)."""
    url = template.format(chrom=chrom)

    def read():
        cwd = os.getcwd()
        os.chdir(cache)
        try:
            with pysam.VariantFile(url) as vf:
                vf.subset_samples([sample])
                for rec in vf.fetch(chrom, max(0, start - 1 - pad), end + pad):
                    gt = rec.samples[sample].get("GT") or ()
                    if any(a not in (None, 0) for a in gt):
                        return True
                return False
        finally:
            os.chdir(cwd)
    return retry(read, f"base variants {sample} {chrom}:{start}")


def stress_variant(r, fa, w: dict, avoid: set, tag: str):
    """One variant in stress window w, written left-aligned (as callers report it)."""
    chrom, fs, fe, ctx = w["chrom"], w["feature_start"], w["feature_end"], w["context"]
    base = {"gene": w["name"], "chrom": chrom, "inheritance": "NA", "haplotype": "", "context": ctx,
            "tract": [fs, fe]}
    if ctx in ("homopolymer", "str"):
        unit = w["unit"]
        anchor = fa.fetch(chrom, fs - 2, fs - 1).upper()
        direction = w.get("direction") or (-1 if r.random() < 0.5 else 1)  # a window may fix it (population set)
        if direction < 0:
            ref, alt, kind = anchor + unit, anchor, f"-1 unit ({unit})"
        else:
            ref, alt, kind = anchor, anchor + unit, f"+1 unit ({unit})"
        return dict(base, allele_id=f"STRESS_{tag}", pos=fs - 1, ref=ref, alt=alt, name=f"stress {ctx} {kind}")

    for _ in range(100):
        pos = r.randint(fs, fe)
        if any(c == chrom and abs(pos - p) < 50 for c, p in avoid):
            continue
        b = fa.fetch(chrom, pos - 1, pos).upper()
        if b in BASES:
            return dict(base, allele_id=f"STRESS_{tag}", pos=pos, ref=b, alt=r.choice([x for x in BASES if x != b]),
                        name=f"stress {ctx} SNV")
    return None


def linked_rows(w: dict, row: dict) -> list[dict]:
    """The variants that travel with a population indel (window key "linked", from PopulationIndels.linked),
    as extra members of the same stress unit, planted on the same haplotype."""
    return [dict(row, allele_id=f"{row['allele_id']}_L{i + 1}", pos=x["pos"], ref=x["ref"], alt=x["alt"],
                 name=f"{row['name']}, linked variant") for i, x in enumerate(w.get("linked") or [])]
