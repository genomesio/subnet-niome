"""Render each designed patient into reads (uc04sim step D, short-read track).

Per patient:
  1. extract   real reads of the base sample from its 1000 Genomes CRAM (aligned to the full GRCh38 analysis
               set; decoded with the pinned no-alt analysis set, whose primary contigs are identical), over panel,
               homologous, control and this round's stress regions with flanks; complete pairs only
  2. plant     in-house haplotype planter: each read pair is assigned to a haplotype from the base's own
               heterozygous SNPs (read-backed phasing), and the variant is written into every read of the
               planned haplotype(s). Compound heterozygotes end up truly in trans. (uc04sim's BAMSurgeon planter is
               not part of the component.)
  3. downsample to the planned depth (deterministic per read), rename every read (original names would
               reveal the base sample), strip all tags, write FASTQ
  4. realign   minimap2 -ax sr (pinned 2.28) against the pinned GRCh38 no-alt analysis set, fixmate, sort, mark
               duplicates (uc04sim used bwa mem against the full analysis set); the @PG lines are replaced by
               one fixed line, so the BAM bytes do not depend on the host

Outputs: <task>/public/<P>.bam(.bai), <task>/private/render/<P>.json (render log) and, for QC only,
<task>/private/control/<P>.bam: the same reads with no edits. The renderer reads plans and never writes truth.
"""
from __future__ import annotations

import contextlib
import fcntl
import gzip
import os
import shutil
import subprocess
import time
from pathlib import Path

import pysam

from ...config import MINIMAP2
from .common import (bed_regions, remote_index, clean_bam_header, h_hex, h_int, is_haploid_x, log, read_json, retry, revcomp,
                     unit_float, write_json)


# ----------------------------------------------------------------------------- 1. extract
def extract_pairs(cfg, plan, ref_dir: Path, fa_path: Path, cache: Path):
    """``ref_dir``: the round's private/regions (extract.bed, panel.bed)."""
    url = plan["base_reads_url"]

    def read():
        cwd = os.getcwd()
        os.chdir(cache)  # htslib caches the remote CRAM index here
        try:
            with pysam.AlignmentFile(url, "rc", reference_filename=str(fa_path)) as cram:
                header = cram.header.to_dict()
                pairs = {}
                for chrom, s0, e, _ in bed_regions(ref_dir / "extract.bed"):
                    for r in cram.fetch(chrom, s0, e):
                        if r.is_secondary or r.is_supplementary or not r.is_paired or r.query_sequence is None:
                            continue
                        slot = pairs.setdefault(r.query_name, [None, None])
                        slot[0 if r.is_read1 else 1] = r
                return header, pairs
        finally:
            os.chdir(cwd)
    header, pairs = retry(read, f"reads of {plan['base_sample']}")
    complete = {q: v for q, v in pairs.items() if v[0] is not None and v[1] is not None}
    return header, complete


def panel_depth(pairs, ref_dir: Path) -> float:
    regs = bed_regions(ref_dir / "panel.bed")
    total = sum(e - s for _, s, e, _ in regs)
    bases = 0
    for pr in pairs.values():
        for r in pr:
            if r.is_unmapped:
                continue
            for c, s, e, _ in regs:
                if r.reference_name == c and r.reference_end and r.reference_start < e and r.reference_end > s:
                    bases += min(e, r.reference_end) - max(s, r.reference_start)
    return bases / total


# ----------------------------------------------------------------------------- 2a. haplotype planter
def het_snps(cfg, plan, ref_dir: Path, cache: Path):
    """Heterozygous PASS SNVs of the base in the extraction regions (1000 Genomes 30x call set)."""
    tmpl = cfg["resources"]["genotype_vcf_url_template"]
    out = []
    for chrom, s0, e, _ in bed_regions(ref_dir / "extract.bed"):
        def read():
            url = tmpl.format(chrom=chrom)
            got = []
            with pysam.VariantFile(url, index_filename=remote_index(url, cache)) as vf:
                vf.subset_samples([plan["base_sample"]])
                for rec in vf.fetch(chrom, s0, e):
                    if len(rec.alts or ()) != 1 or len(rec.ref) != 1 or len(rec.alts[0]) != 1:
                        continue
                    if rec.filter.keys() not in ([], ["PASS"]):
                        continue
                    gt = rec.samples[plan["base_sample"]]["GT"]
                    if gt and sorted(x for x in gt if x is not None) == [0, 1]:
                        got.append((chrom, rec.pos, rec.ref, rec.alts[0]))
            return got
        out += retry(read, f"het SNPs of {plan['base_sample']} {chrom}:{s0}")
    return sorted(set(out))


def read_votes(pairs, snps):
    """For each pair, the allele (0 ref, 1 alt) it shows at each heterozygous SNP it covers."""
    by_chrom = {}
    for i, (c, p, ref, alt) in enumerate(snps):
        by_chrom.setdefault(c, []).append((p, i, ref, alt))
    votes = {}
    for q, pr in pairs.items():
        v = {}
        for r in pr:
            if r.is_unmapped or r.reference_name not in by_chrom:
                continue
            lst = by_chrom[r.reference_name]
            s, e = r.reference_start, r.reference_end
            cand = [x for x in lst if s < x[0] <= e]
            if not cand:
                continue
            ap = {rp: qp for qp, rp in r.get_aligned_pairs(matches_only=True)}
            for p, i, ref, alt in cand:
                qp = ap.get(p - 1)
                if qp is None or r.query_qualities[qp] < 13:
                    continue
                b = r.query_sequence[qp]
                if b == ref:
                    v[i] = 0
                elif b == alt:
                    v[i] = 1
        if v:
            votes[q] = v
    return votes


def phase_blocks(snps, votes):
    """Read-backed phasing: link consecutive heterozygous SNPs that share read pairs.
    Returns block id and phase (0/1) per SNP index."""
    links = {}
    for v in votes.values():
        ks = sorted(v)
        for a, b in zip(ks, ks[1:]):
            if snps[a][0] != snps[b][0]:
                continue
            same = v[a] == v[b]
            l = links.setdefault((a, b), [0, 0])
            l[0 if same else 1] += 1
    block, phase = {}, {}
    cur = -1
    for i in range(len(snps)):
        prev = i - 1
        l = links.get((prev, i)) if prev >= 0 else None
        if l and sum(l) >= 2 and max(l) / sum(l) >= 0.8:
            block[i] = block[prev]
            phase[i] = phase[prev] ^ (0 if l[0] >= l[1] else 1)
        else:
            cur += 1
            block[i] = cur
            phase[i] = 0
    return block, phase


def pair_haplotype(qvotes, block, phase, target_block):
    """Haplotype (0/1) of a pair relative to target_block, or None if the pair has no informative SNP there."""
    if not qvotes:
        return None
    s = [qvotes[i] ^ phase[i] for i in qvotes if block[i] == target_block]
    if not s:
        return None
    ones = sum(s)
    if ones * 2 == len(s):
        return None
    return 1 if ones * 2 > len(s) else 0


def edit_read(read, v, fa):
    """(seq, qual) of the read in reference orientation with variant v written in, or None if the read
    does not cover it cleanly. Read length is kept: a deletion pulls in the next reference bases."""
    seq, qual = read.query_sequence, list(read.query_qualities)
    refmap = {rp: q for q, rp in read.get_aligned_pairs(matches_only=True)}
    pos0, ref, alt = v["pos"] - 1, v["ref"], v["alt"]
    chrom = read.reference_name
    if len(ref) == 1 and len(alt) == 1:
        q = refmap.get(pos0)
        if q is None:
            return None
        return seq[:q] + alt + seq[q + 1:], qual
    if len(ref) > len(alt):  # deletion; VCF anchor base at pos0
        L = len(ref) - len(alt)
        qa, qb = refmap.get(pos0), refmap.get(pos0 + L + 1)
        if qa is None or qb is None or qb != qa + L + 1:
            return None
        new, nq = seq[:qa + 1] + seq[qb:], qual[:qa + 1] + qual[qb:]
        if read.is_reverse:  # the read's 5' end is on the right: extend to the left
            pad = fa.fetch(chrom, max(0, read.reference_start - L), read.reference_start).upper()
            return pad + new, [nq[0]] * len(pad) + nq
        pad = fa.fetch(chrom, read.reference_end, read.reference_end + L).upper()
        return new + pad, nq + [nq[-1]] * len(pad)
    ins = alt[len(ref):]  # insertion after the anchor
    qa, qb = refmap.get(pos0), refmap.get(pos0 + 1)
    if qa is None or qb is None or qb != qa + 1:
        return None
    new = seq[:qa + 1] + ins + seq[qa + 1:]
    nq = qual[:qa + 1] + [qual[qa]] * len(ins) + qual[qa + 1:]
    if read.is_reverse:
        return new[len(ins):], nq[len(ins):]
    return new[:len(seq)], nq[:len(seq)]


def plant_haplotype(plan, pairs, snps, fa):
    """In-house haplotype-aware planter. Returns {qname: [(seq, qual), (seq, qual)]} in reference orientation
    for edited pairs, and a log."""
    votes = read_votes(pairs, snps)
    block, phase = phase_blocks(snps, votes)
    pseed = plan["patient_seed"]
    edits, logd = {}, {"het_snps": len(snps), "phase_blocks": len(set(block.values())), "alleles": {}}
    unit_blocks = {}

    def nearest_block(v):
        near = [(abs(s[1] - v["pos"]), i) for i, s in enumerate(snps) if s[0] == v["chrom"] and abs(s[1] - v["pos"]) <= 1000]
        return block[min(near)[1]] if near else None

    # the alleles of a compound heterozygote share one reference phase block, so "haplotype 0/1" means the same
    # chromosome for both (otherwise a pair could carry both alleles)
    shared = None
    if plan["kind"] == "comphet":
        bl = [nearest_block(v) for p in plan["planted"] if p["role"] == "causal" for v in p["variants"]]
        shared = next((b for b in bl if b is not None), None)
        logd["compound_het_phase"] = (
            "in trans within one phase block of the base's own SNPs" if bl and all(b == shared for b in bl) and shared is not None
            else "in trans; anchored to the base's SNPs on one side only" if shared is not None
            else "in trans by a consistent random split of read pairs (no heterozygous SNP within 1 kb)")
    for p in plan["planted"]:
        for v in p["variants"]:
            tb = shared if (shared is not None and p["role"] == "causal") else nearest_block(v)
            unit_blocks.setdefault(p["unit"], set()).add(tb)
            haploid = len(p["haps"]) == 2 or is_haploid_x(v["chrom"], v["pos"], plan["sex"])
            n_edit = n_cover = n_phased = 0
            for q in sorted(pairs):
                pr = pairs[q]
                cov = [r for r in pr if not r.is_unmapped and r.reference_name == v["chrom"]
                       and r.reference_start <= v["pos"] - 1 < r.reference_end]
                if not cov:
                    continue
                n_cover += 1
                if haploid:
                    hap_ok = True
                else:
                    h = pair_haplotype(votes.get(q), block, phase, tb) if tb is not None else None
                    if h is None:
                        h = h_int(pseed, "hap", q) % 2
                    else:
                        n_phased += 1
                    hap_ok = h in p["haps"]
                if not hap_ok:
                    continue
                cur = edits.get(q) or [None, None]
                for r in cov:
                    idx = 0 if r.is_read1 else 1
                    if cur[idx] is not None:
                        continue  # one edit per read; a second nearby variant on the same read is skipped
                    res = edit_read(r, v, fa)
                    if res is not None:
                        cur[idx] = res
                        n_edit += 1
                edits[q] = cur
            logd["alleles"][v["allele_id"]] = {"pairs_covering": n_cover, "reads_edited": n_edit,
                                              "pairs_phased_by_snps": n_phased, "phase_block": tb}
    return {q: v for q, v in edits.items() if v != [None, None]}, logd


# ----------------------------------------------------------------------------- 3-4. FASTQ, realign
def write_fastq(plan, pairs, edits, keep_frac, r1_path: Path, r2_path: Path):
    """Downsample, rename, restore sequencing orientation. `edits` maps qname -> [(seq, qual)|None]*2 in reference
    orientation (haplotype planter); for BAMSurgeon output pass edits={} and the planted reads as `pairs`."""
    pseed = plan["patient_seed"]
    n = 0
    with gzip.open(r1_path, "wt", compresslevel=1) as f1, gzip.open(r2_path, "wt", compresslevel=1) as f2:
        for q in sorted(pairs, key=lambda x: h_hex(pseed, "order", x)):
            if unit_float(pseed, "keep", q) >= keep_frac:
                continue
            name = h_hex(pseed, "name", q)[:24]
            e = edits.get(q, [None, None])
            for idx, (fh, r) in enumerate(zip((f1, f2), pairs[q])):
                if e[idx] is not None:
                    seq, qual = e[idx]
                else:
                    seq, qual = r.query_sequence, list(r.query_qualities)
                if r.is_reverse:
                    seq, qual = revcomp(seq), qual[::-1]
                fh.write(f"@{name}\n{seq}\n+\n{''.join(chr(min(x, 60) + 33) for x in qual)}\n")
            n += 1
    return n


def threads() -> int:
    return int(os.environ.get("NIOME_RD_THREADS") or min(16, os.cpu_count() or 4))


MM2_GB = 12   # resident size of minimap2 with the whole-genome short-read index


def _available_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for l in fh:
                if l.startswith("MemAvailable:"):
                    return int(l.split()[1]) / 2**20
    except OSError:
        pass
    return 2.0 * MM2_GB


@contextlib.contextmanager
def minimap2_slot(lock_dir: Path, max_slots: int = 16):
    """Hold one of the host's minimap2 slots (fcntl locks on files in ``lock_dir``, shared by every build on
    the host). The number of slots is ``NIOME_RD_MM2_SLOTS``, or set by whoever takes a slot while all are free:
    available memory / 13 GB (12 GB per minimap2, 1 GB spare), at least 1. Only scheduling: output does not
    depend on it."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    while True:
        fixed = os.environ.get("NIOME_RD_MM2_SLOTS")
        handles, held = [], 0
        for i in range(max_slots):
            fh = open(lock_dir / f"minimap2.{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                handles.append((i, fh))
            except OSError:
                held += 1
                fh.close()
        stamp = lock_dir / "slots"
        if fixed:
            n = int(fixed)
        elif held == 0 or not stamp.exists():
            # nobody runs minimap2: size the slots from the memory free now (a running minimap2 needs ~40 s to
            # load its index, so memory measured while others hold slots would over-admit)
            n = max(1, int(_available_gb() // (MM2_GB + 1)))
            stamp.write_text(str(n))
        else:
            n = int(stamp.read_text() or 1)
        mine = next(((i, fh) for i, fh in handles if i < n), None) if held < n else None
        for i, fh in handles:
            if mine is None or i != mine[0]:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
        if mine is not None:
            try:
                yield
            finally:
                fcntl.flock(mine[1], fcntl.LOCK_UN)
                mine[1].close()
            return
        time.sleep(2)


def align(plan, mmi: Path, r1: Path, r2: Path, out_bam: Path, tmp: Path):
    """minimap2 -ax sr (pinned) -> fixmate -> coordinate sort -> markdup; no @PG lines from the tools.
    minimap2 writes records in input order whatever the thread count, so the BAM is deterministic."""
    rg = f"@RG\\tID:{plan['patient']}\\tSM:{plan['patient']}\\tPL:ILLUMINA\\tLB:{plan['patient']}"
    sam = tmp / "aln.sam"
    with minimap2_slot(Path(mmi).parent / ".locks"), open(sam, "w") as out, open(tmp / "minimap2.log", "w") as err:
        r = subprocess.run([MINIMAP2, "-ax", "sr", "-t", str(threads()), "-R", rg, str(mmi), str(r1), str(r2)],
                           stdout=out, stderr=err)
    if r.returncode != 0:
        err = (tmp / "minimap2.log").read_text()[-500:]
        raise RuntimeError(f"minimap2 failed for {plan['patient']} (exit {r.returncode}"
                           + (", killed: out of memory?" if r.returncode < 0 else "") + f"): {err}")
    pysam.fixmate("--no-PG", "-m", "-O", "bam", str(sam), str(tmp / "fixmate.bam"))
    sam.unlink()
    pysam.sort("--no-PG", "-@", str(min(4, threads())), "-o", str(tmp / "sorted.bam"), str(tmp / "fixmate.bam"))
    pysam.markdup("--no-PG", "-s", str(tmp / "sorted.bam"), str(out_bam), catch_stdout=False)
    clean_bam_header(out_bam)


# ----------------------------------------------------------------------------- driver
def render_patient(cfg, regions_dir: Path, task_dir: Path, pid: str, mmi: Path, cache: Path):
    """Patient BAM to public/, control BAM (same reads, no edits) to private/control/, log to private/render/."""
    plan = read_json(task_dir / "private" / "plans" / f"{pid}.json")
    fa_path = Path(cfg["_reference"])
    fa = pysam.FastaFile(str(fa_path))
    tmp = task_dir / f"tmp_render_{pid}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        log("render", pid, "extract", plan["base_sample"])
        header, pairs = extract_pairs(cfg, plan, regions_dir, fa_path, cache)
        depth = panel_depth(pairs, regions_dir)
        keep = min(1.0, plan["target_depth"] / depth) if depth else 1.0
        rlog = {"patient": pid, "planter": plan["planter"], "pairs_extracted": len(pairs),
                "base_panel_depth": round(depth, 1), "keep_fraction": round(keep, 4)}
        if plan["planter"] != "haplotype":
            raise ValueError(f"planter {plan['planter']!r} is not part of the rd component (haplotype only)")
        log("render", pid, f"plant ({len(pairs)} pairs, base depth {depth:.1f}x)")
        snps = het_snps(cfg, plan, regions_dir, cache)
        edits, plog = plant_haplotype(plan, pairs, snps, fa)
        rlog["planting"] = plog
        n = write_fastq(plan, pairs, edits, keep, tmp / "R1.fq.gz", tmp / "R2.fq.gz")
        rlog["pairs_written"] = n
        log("render", pid, f"realign {n} pairs (minimap2 sr, GRCh38 no-alt)")
        (task_dir / "public").mkdir(exist_ok=True)
        align(plan, mmi, tmp / "R1.fq.gz", tmp / "R2.fq.gz", task_dir / "public" / f"{pid}.bam", tmp)
        cdir = task_dir / "private" / "control"
        cdir.mkdir(parents=True, exist_ok=True)
        write_fastq(plan, pairs, {}, keep, tmp / "C1.fq.gz", tmp / "C2.fq.gz")
        align(plan, mmi, tmp / "C1.fq.gz", tmp / "C2.fq.gz", cdir / f"{pid}.bam", tmp)
        write_json(task_dir / "private" / "render" / f"{pid}.json", rlog)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("render", pid, "done")
    return rlog
