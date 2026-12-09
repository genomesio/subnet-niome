"""Shared helpers of the rd component (from uc04sim.common): seeds, hashing, catalogue, VCF writing, read-level
variant support. Short-read track only: the long-read helpers (junction support, split-read deletion support)
stay in Vinh's research pipeline."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

import pysam

VERSION = "0.6.0+niome.2"
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
# GRCh38 pseudo-autosomal regions on chrX: males are diploid here
PAR_X = [(10001, 2781479), (155701383, 156030895)]
_LOG = [None]


def set_log(fn):
    _LOG[0] = fn


def log(step: str, *a):
    msg = " ".join(str(x) for x in (f"[rd:{step}]",) + a)
    if _LOG[0] is not None:
        _LOG[0](msg, flush=True)
    else:
        print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- seeds and hashes
def h_hex(*parts) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def h_int(*parts) -> int:
    return int(h_hex(*parts)[:16], 16)


def rng_for(*parts) -> random.Random:
    return random.Random(h_int(*parts))


def unit_float(*parts) -> float:
    """Deterministic number in [0, 1) from the parts."""
    return (h_int(*parts) % 10**9) / 10**9


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- catalogue
def load_catalogue(path: Path) -> list[dict]:
    rows = [l for l in Path(path).read_text().splitlines() if l and not l.startswith("#")]
    out = []
    for r in csv.DictReader(rows, delimiter="\t"):
        r["pos"] = int(r["pos"])
        r["haplotype"] = r.get("haplotype") or ""
        r["end"] = int(r["end"]) if r.get("end") else None
        if is_sv(r) and not r["end"]:
            raise ValueError(f"catalogue: structural allele {r['allele_id']} needs an end coordinate")
        out.append(r)
    return out


def is_sv(v: dict) -> bool:
    """A structural allele: written VCF-style as REF = anchor base at pos, ALT = <DEL>, end = last deleted base."""
    return v.get("alt", "").startswith("<")


def sv_span(v: dict) -> tuple[int, int]:
    """0-based half-open span of the deleted bases."""
    return v["pos"], v["end"]


def variant_span(v: dict) -> tuple[int, int]:
    """0-based half-open reference span touched by a variant (point variants: the REF bases)."""
    return sv_span(v) if is_sv(v) else (v["pos"] - 1, v["pos"] - 1 + len(v["ref"]))


def catalogue_units(catalogue: list[dict]) -> dict[str, list[dict]]:
    """Scored units: a haplotype id groups its members; any other allele is its own unit."""
    units: dict[str, list[dict]] = {}
    for a in catalogue:
        units.setdefault(a["haplotype"] or a["allele_id"], []).append(a)
    return units


def is_haploid_x(chrom: str, pos: int, sex: str) -> bool:
    return sex == "male" and chrom == "chrX" and not any(s <= pos <= e for s, e in PAR_X)


# ----------------------------------------------------------------------------- sequence and reads
def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def supports_alt(read, pos: int, ref: str, alt: str, slack: int = 10):
    """Does an aligned read carry the allele (pos 1-based)? None if the read does not cover it cleanly.
    Indels are matched by length within +-slack bp of the position (in a repeat the aligner may place the indel
    anywhere along the tract, so pass the tract length plus 10 there)."""
    if len(ref) == 1 and len(alt) == 1:
        for q, rp in read.get_aligned_pairs(matches_only=True):
            if rp == pos - 1:
                return read.query_sequence[q] == alt
        return None
    d = len(ref) - len(alt)
    if read.reference_start is None or read.cigartuples is None:
        return None
    if not (read.reference_start <= pos - slack - 1 and read.reference_end >= pos + abs(d) + slack):
        return None
    cig_pos = read.reference_start
    for op, ln in read.cigartuples:
        if op == 2 and d > 0 and ln == d and abs(cig_pos - pos) <= slack:
            return True
        if op == 1 and d < 0 and ln == -d and abs(cig_pos - pos) <= slack:
            return True
        if op in (0, 2, 3, 7, 8):
            cig_pos += ln
    return False


def clean_bam_header(bam: Path):
    """Replace the @PG lines (which record the operator's file paths and tool command lines) with one fixed line,
    so an evaluation BAM tells a caller nothing about how or where it was made, and its bytes do not depend on
    the host (the task digest covers it)."""
    bam = Path(bam)
    with pysam.AlignmentFile(str(bam)) as src:
        hdr = src.header.to_dict()
        hdr["PG"] = [{"ID": "niome-rd", "PN": "niome-rd", "VN": VERSION}]
        tmp = bam.with_suffix(".reheader.bam")
        with pysam.AlignmentFile(str(tmp), "wb", header=hdr) as out:
            for r in src.fetch(until_eof=True):
                out.write(r)
    tmp.replace(bam)
    pysam.index(str(bam))


# ----------------------------------------------------------------------------- VCF
def write_truth_vcf(path: Path, sample: str, records: list[tuple], fasta_fai: Path | None):
    """records: (chrom, pos, id, ref, alt, info, gt). Written bgzipped and indexed."""
    lines = ["##fileformat=VCFv4.2", f"##source=niome-rd-{VERSION}"]
    if fasta_fai and Path(fasta_fai).exists():
        for l in Path(fasta_fai).read_text().splitlines():
            c, ln = l.split("\t")[:2]
            if c.startswith("chr") and "_" not in c:
                lines.append(f"##contig=<ID={c},length={ln}>")
    lines += [
        '##INFO=<ID=UNIT,Number=1,Type=String,Description="Scored unit; members of a haplotype share it">',
        '##INFO=<ID=ROLE,Number=1,Type=String,Description="causal, control, stress or background_pathogenic">',
        '##INFO=<ID=STRATUM,Number=1,Type=String,Description="known, novel, control or stress_<context>">',
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene">',
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="Last deleted base of a structural variant">',
        '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length of the structural variant (negative for deletions)">',
        '##ALT=<ID=DEL,Description="Deletion">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}",
    ]
    order = chrom_order(fasta_fai)
    for r in sorted(records, key=lambda x: (order.get(x[0], 10**6), x[1], x[3], x[4])):
        lines.append(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t.\tPASS\t{r[5]}\tGT\t{r[6]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.with_suffix("")  # .vcf
    raw.write_text("\n".join(lines) + "\n")
    pysam.tabix_compress(str(raw), str(path), force=True)
    pysam.tabix_index(str(path), preset="vcf", force=True)
    raw.unlink()


def chrom_order(fai: Path | None) -> dict:
    if not fai or not Path(fai).exists():
        return {f"chr{c}": i for i, c in enumerate(list(map(str, range(1, 23))) + ["X", "Y"])}
    return {l.split("\t")[0]: i for i, l in enumerate(Path(fai).read_text().splitlines())}


def read_vcf_records(path: Path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for l in fh:
            if l.startswith("#"):
                continue
            yield l.rstrip("\n").split("\t")


def bed_regions(path: Path) -> list[tuple[str, int, int, str]]:
    out = []
    for l in Path(path).read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            f = l.split("\t")
            out.append((f[0], int(f[1]), int(f[2]), f[3] if len(f) > 3 else ""))
    return out


def remote_index(url: str, cache: Path, ext: str = ".tbi") -> str:
    """Local copy of a remote file's index, downloaded once into ``cache`` and published atomically (a pid-suffixed
    temporary file renamed into place), so parallel workers never read a torn index."""
    import os
    import urllib.request
    local = Path(cache) / (os.path.basename(url) + ext)
    if not local.exists():
        data = retry(lambda: urllib.request.urlopen(url + ext, timeout=300).read(), f"index {url}")
        tmp = local.with_name(f"{local.name}.{os.getpid()}.part")
        tmp.write_bytes(data)
        tmp.replace(local)
    return str(local)


def retry(fn, what: str, tries: int = 5, wait: float = 5.0):
    """Remote reads over https are sometimes cut off ("truncated file"): read again."""
    import time
    for attempt in range(tries):
        try:
            return fn()
        except (OSError, ValueError) as e:
            if attempt == tries - 1:
                raise
            log("net", f"{what}: {type(e).__name__}: {e}; retrying")
            time.sleep(wait * (attempt + 1))
