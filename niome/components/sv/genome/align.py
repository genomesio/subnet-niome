"""Align simulated reads and emit a coordinate-sorted GRCh38 BAM.

Protocol (v4): minimap2 2.28-r1209 -ax sr against the padded evaluation windows only, lifted back to
GRCh38 coordinates, then deletion-spanning split reads are merged into gapped alignments
(``splitmerge.py``) so DeepVariant can see SV-sized deletions. Every validator aligns identically. Reads cannot mismap to paralogs outside the
windows, so difficult-region performance is optimistic (documented in docs/design.md).
"""
from __future__ import annotations

import os
import subprocess

import pysam

from ....config import MINIMAP2
from .splitmerge import merge_splits


def write_window_fasta(path, fasta: pysam.FastaFile, windows):
    with open(path, "w") as fh:
        for w in windows:
            seq = fasta.fetch(w.chrom, w.start, w.end)
            fh.write(f">{w.name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")


def _lift_sa(sa: str, lift):
    out = []
    for ent in sa.rstrip(";").split(";"):
        if not ent:
            continue
        f = ent.split(",")
        chrom, off = lift[f[0]]
        f[0] = chrom
        f[1] = str(int(f[1]) + off)
        out.append(",".join(f))
    return ";".join(out) + ";"


def align(fq1, fq2, out_bam, fasta: pysam.FastaFile, windows, workdir, threads=8, read_group="niome",
          split_min_del: int = 50):
    """minimap2 (pinned 2.28) -ax sr against the padded window sequences only (protocol: every validator
    aligns identically), lifted back to GRCh38 coordinates in a sorted, indexed BAM. ``split_min_del`` > 0
    merges split reads spanning deletions of at least that many bp into one gapped alignment."""
    os.makedirs(workdir, exist_ok=True)
    target = os.path.join(workdir, "windows.fa")
    write_window_fasta(target, fasta, windows)
    lift = {w.name: (w.chrom, w.start) for w in windows}
    sam = os.path.join(workdir, "aln.sam")
    rg = f"@RG\\tID:{read_group}\\tSM:SAMPLE\\tPL:ILLUMINA"
    with open(sam, "w") as fh:
        subprocess.run([MINIMAP2, "-ax", "sr", "-t", str(threads), "-R", rg, "--secondary=no",
                        target, fq1, fq2], stdout=fh, stderr=subprocess.DEVNULL, check=True)
    header = {"HD": {"VN": "1.6", "SO": "unsorted"},
              "SQ": [{"SN": c, "LN": fasta.get_reference_length(c)} for c in fasta.references],
              "RG": [{"ID": read_group, "SM": "SAMPLE", "PL": "ILLUMINA"}],
              "PG": [{"ID": "niome", "PN": "niome-taskgen"}]}
    tid = {c: i for i, c in enumerate(fasta.references)}
    unsorted = os.path.join(workdir, "aln.unsorted.bam")
    with pysam.AlignmentFile(sam, "r") as src, pysam.AlignmentFile(unsorted, "wb", header=header) as dst:
        for a in src:
            if a.flag & 0x100:
                continue
            d = a.to_dict()
            if lift is not None:
                for key_c, key_p in (("ref_name", "ref_pos"), ("next_ref_name", "next_ref_pos")):
                    c = d[key_c]
                    if c in lift:
                        chrom, off = lift[c]
                        d[key_c] = chrom
                        if d[key_p] != "0":
                            d[key_p] = str(int(d[key_p]) + off)
                d["tags"] = ["SA:Z:" + _lift_sa(t[5:], lift) if t.startswith("SA:Z:") else t
                             for t in d.get("tags", [])]
            dst.write(pysam.AlignedSegment.from_dict(d, dst.header))
    os.remove(sam)
    if split_min_del > 0:
        presorted = os.path.join(workdir, "aln.sorted.bam")
        pysam.sort("--no-PG", "-@", str(min(threads, 4)), "-m", "128M", "-o", presorted, unsorted)
        merge_splits(presorted, out_bam, min_del=split_min_del)
        os.remove(presorted)
    else:
        pysam.sort("--no-PG", "-@", str(min(threads, 4)), "-m", "128M", "-o", out_bam, unsorted)
        pysam.index(out_bam)
    os.remove(unsorted)
    return out_bam
