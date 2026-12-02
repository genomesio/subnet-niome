"""Build an evaluation task bundle from a seed.

Public bundle (given to miner containers, read-only):
    reads.bam, reads.bam.bai    10x 2x150 paired-end, aligned to GRCh38
    regions.bed                 windows to call in (whole windows; miners must not rely on them
                                being SV-enriched — calls outside are ignored)
    task.json                   protocol + task id + reference name (no truth, no seed)

Private bundle (validator only):
    truth.vcf.gz(.tbi)          planted SVs (exact)
    confident.bed               scoring regions (windows minus the read-unreachable pads)
    strata.json                 per-truth labels: type, size bin, rare (gene/ClinVar), difficult
    windows.json, seed.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile

import pysam

from ..config import Config, PROTOCOL_VERSION
from ..intervals import Intervals
from ..seeding import rng
from .align import align
from .decoys import window_candidates
from .discover import write_candidates
from .planter import VCF_HEADER_INFO, build_haplotypes, plan_svs, sv_to_vcf_fields
from .simulate import simulate_pairs, write_fastq
from .windows import load_bed, load_clinvar, select_windows


def task_id_from_seed(seed: str) -> str:
    return hashlib.sha256(("task:" + seed).encode()).hexdigest()[:16]


def _write_truth_vcf(path, fasta, records):
    lines = ["##fileformat=VCFv4.2", "##source=niome-planter"]
    lines += [f"##contig=<ID={c},length={fasta.get_reference_length(c)}>" for c in fasta.references]
    lines += VCF_HEADER_INFO
    lines.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE")
    order = {c: i for i, c in enumerate(fasta.references)}
    records.sort(key=lambda x: (order[x[0]], x[1]))
    for i, (c, p, ref, alt, info, gt) in enumerate(records):
        inf = ";".join(f"{k}={v}" for k, v in info.items())
        lines.append(f"{c}\t{p}\tsv{i}\t{ref}\t{alt}\t.\tPASS\t{inf}\tGT\t{gt}")
    plain = path[:-3] if path.endswith(".gz") else path
    with open(plain, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pysam.tabix_compress(plain, path, force=True)
    os.remove(plain)
    pysam.tabix_index(path, preset="vcf", force=True)


def build_task(seed: str, outdir: str, cfg: Config | None = None,
               keep_fastq: bool = False, log=print) -> dict:
    cfg = cfg or Config()
    spec, paths = cfg.task, cfg.paths
    pub = os.path.join(outdir, "public")
    priv = os.path.join(outdir, "private")
    os.makedirs(pub, exist_ok=True)
    os.makedirs(priv, exist_ok=True)
    fasta = pysam.FastaFile(paths.reference)
    chroms = set(spec.chroms)
    clinvar = load_clinvar(paths.clinvar_sv, chroms)
    genes = load_bed(paths.mendelian_bed, chroms)
    windows = select_windows(seed, spec, paths, fasta, clinvar, genes)
    log(f"[task] {len(windows)} windows selected", flush=True)
    gene_iv = Intervals.from_list((c, s, e) for c, s, e, _ in genes)
    clinvar_iv = Intervals.from_list((c, s, max(e, s + 1)) for c, s, e, *_ in clinvar)
    difficult = Intervals.read_bed(paths.difficult_bed, chroms={w.chrom for w in windows})

    records, strata, pairs, cands = [], [], [], []
    n_cand = {"truth": 0, "near": 0, "phantom": 0}
    confident = Intervals()
    for w in windows:
        r = rng(seed, "window", w.idx)
        ref = fasta.fetch(w.chrom, w.start, w.end)
        local = [(t, s - w.start, e - w.start, vid, gene) for c, s, e, t, vid, gene in clinvar
                 if c == w.chrom and w.start + spec.window_pad <= s < w.end - spec.window_pad]
        svs = plan_svs(r, ref, spec, local)
        h0, h1 = build_haplotypes(r, ref, svs, spec)
        pairs.append(simulate_pairs(r, (h0, h1), spec))
        wc, wn = window_candidates(rng(seed, "decoy", w.idx), ref, w.chrom, w.start, svs, spec, local)
        cands += wc
        for k, v in wn.items():
            n_cand[k] += v
        confident.add(w.chrom, w.start + spec.window_pad // 2, w.end - spec.window_pad // 2)
        for sv in svs:
            rec = sv_to_vcf_fields(sv, ref, w.chrom, w.start, w.name)
            records.append(rec)
            s0 = w.start + sv.ref_span[0]
            e0 = w.start + sv.ref_span[1]
            strata.append({
                "chrom": w.chrom, "pos": rec[1], "svtype": sv.svtype, "svlen": abs(rec[4]["SVLEN"]),
                "gt": sv.gt, "origin": sv.origin, "window": w.name,
                "rare": bool(sv.origin == "clinvar" or gene_iv.overlaps(w.chrom, s0 - 500, e0 + 500)
                             or clinvar_iv.overlaps(w.chrom, s0 - 500, e0 + 500)),
                "difficult": bool(difficult.overlap_bp(w.chrom, s0 - 100, e0 + 100) > 0),
            })
        log(f"[task] {w.name} {w.chrom}:{w.start}-{w.end} ({w.anchor}) {len(svs)} SVs", flush=True)
    confident.finalize()

    tmp = tempfile.mkdtemp(prefix="svs_task_", dir=outdir)
    try:
        fq1, fq2 = os.path.join(tmp, "r1.fq"), os.path.join(tmp, "r2.fq")
        n = write_fastq(fq1, fq2, pairs, rng(seed, "fastq"))
        del pairs
        log(f"[task] {n} read pairs simulated; aligning", flush=True)
        align(fq1, fq2, os.path.join(pub, "reads.bam"), fasta, windows, tmp, threads=spec.align_threads,
              split_min_del=spec.split_merge_min_del)
        if keep_fastq:
            shutil.move(fq1, os.path.join(priv, "r1.fq"))
            shutil.move(fq2, os.path.join(priv, "r2.fq"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    tid = task_id_from_seed(seed)
    with open(os.path.join(pub, "regions.bed"), "w") as fh:
        for w in windows:
            fh.write(f"{w.chrom}\t{w.start}\t{w.end}\n")
    task_meta = {"protocol": PROTOCOL_VERSION, "task_id": tid, "reference": "GRCh38_no_alt_analysis_set",
                 "reads": "reads.bam", "regions": "regions.bed", "read_length": spec.read_len,
                 "coverage": spec.coverage, "platform": "ILLUMINA", "sample": "SAMPLE",
                 "min_sv_len": cfg.match.sizemin}
    with open(os.path.join(pub, "task.json"), "w") as fh:
        json.dump(task_meta, fh, indent=1)
    _write_truth_vcf(os.path.join(priv, "truth.vcf.gz"), fasta, records)
    write_candidates(os.path.join(priv, "candidates.vcf.gz"), cands, fasta)
    confident.write_bed(os.path.join(priv, "confident.bed"))
    with open(os.path.join(priv, "strata.json"), "w") as fh:
        json.dump(strata, fh)
    with open(os.path.join(priv, "windows.json"), "w") as fh:
        json.dump([w.to_dict() for w in windows], fh, indent=1)
    with open(os.path.join(priv, "seed.txt"), "w") as fh:
        fh.write(seed + "\n")
    with open(os.path.join(outdir, "task.json"), "w") as fh:
        json.dump({**task_meta, "n_truth": len(records), "n_windows": len(windows), "candidates": n_cand,
                   "fingerprint": cfg.task_fingerprint()}, fh, indent=1)
    log(f"[task] {tid}: {len(records)} truth SVs, candidates {n_cand} -> {outdir}", flush=True)
    return {"task_id": tid, "outdir": outdir, "n_truth": len(records)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build an niome evaluation task from a seed")
    ap.add_argument("--seed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--windows", type=int)
    ap.add_argument("--keep-fastq", action="store_true")
    a = ap.parse_args(argv)
    ov = {"task": {"n_windows": a.windows}} if a.windows else {}
    cfg = Config.load(a.config, **ov)
    build_task(a.seed, a.out, cfg, keep_fastq=a.keep_fastq)


if __name__ == "__main__":
    main()
