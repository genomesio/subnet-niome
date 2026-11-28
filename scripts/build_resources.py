#!/usr/bin/env python3
"""Build the resource files the task generator and scorer need.

Small, versioned resources are committed to the repo (resources/):
  mendelian_genes.bed.gz   gene bodies of HPO MENDELIAN genes (GENCODE v46)
  clinvar_sv.tsv.gz        ClinVar P/LP structural variants on GRCh38 (>=50bp)

Large resources are downloaded on demand (resources/cache/, gitignored):
  difficult.bed.gz         GIAB v3.5 union of all difficult regions
  GRCh38 reference         GCA_000001405.15 no-alt analysis set (bgzip + fai + gzi)
"""
import argparse
import gzip
import os
import re
import sys
import urllib.request
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "resources")
CACHE = os.path.join(RES, "cache")

URLS = {
    "gencode": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz",
    "hpo_g2d": "https://purl.obolibrary.org/obo/hp/hpoa/genes_to_disease.txt",
    "clinvar": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz",
    "difficult": "https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/"
                 "v3.5/GRCh38@all/Union/GRCh38_alldifficultregions.bed.gz",
    "ref": "https://storage.googleapis.com/deepvariant/case-study-testdata/GCA_000001405.15_GRCh38_no_alt_analysis_set.fa.gz",
}
CLINVAR_SV_TYPES = {
    "Deletion": "DEL", "copy number loss": "DEL", "Duplication": "DUP", "copy number gain": "DUP",
    "Tandem duplication": "DUP", "Insertion": "INS", "Inversion": "INV",
}


def fetch(key, dest, local=None):
    if os.path.exists(dest):
        return dest
    if local and os.path.exists(local):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.symlink(os.path.abspath(local), dest)
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {URLS[key]}", flush=True)
    urllib.request.urlretrieve(URLS[key], dest + ".part")
    os.rename(dest + ".part", dest)
    return dest


def build_mendelian(gencode, g2d, out):
    mendel = set()
    with open(g2d) as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[2] == "MENDELIAN":
                mendel.add(p[1])
    rows = []
    attr = re.compile(r'gene_name "([^"]+)".*?|gene_type "([^"]+)"')
    with gzip.open(gencode, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            p = line.split("\t", 9)
            if p[2] != "gene" or 'gene_type "protein_coding"' not in p[8]:
                continue
            m = re.search(r'gene_name "([^"]+)"', p[8])
            if m and m.group(1) in mendel and p[0].startswith("chr"):
                rows.append((p[0], int(p[3]) - 1, int(p[4]), m.group(1)))
    del attr
    rows.sort(key=lambda r: (r[0], r[1]))
    with gzip.open(out, "wt") as f:
        f.writelines(f"{c}\t{s}\t{e}\t{g}\n" for c, s, e, g in rows)
    print(f"wrote {out}: {len(rows)} Mendelian genes")


def build_clinvar(summary, out):
    seen = set()
    rows = []
    with gzip.open(summary, "rt") as f:
        hdr = f.readline().lstrip("#").rstrip("\n").split("\t")
        ix = {k: i for i, k in enumerate(hdr)}
        for line in f:
            p = line.rstrip("\n").split("\t")
            t = CLINVAR_SV_TYPES.get(p[ix["Type"]])
            if not t or p[ix["Assembly"]] != "GRCh38":
                continue
            sig = p[ix["ClinicalSignificance"]]
            if "athogenic" not in sig or "onflicting" in sig or "no assertion" in p[ix["ReviewStatus"]]:
                continue
            try:
                s, e = int(p[ix["Start"]]) - 1, int(p[ix["Stop"]])
            except ValueError:
                continue
            if t != "INS" and not (50 <= e - s <= 5_000_000):
                continue
            c = "chr" + p[ix["Chromosome"]]
            key = (c, s, e, t)
            if key in seen:
                continue
            seen.add(key)
            rows.append((c, s, e, t, p[ix["VariationID"]], p[ix["GeneSymbol"]].split(";")[0] or "."))
    rows.sort(key=lambda r: (r[0], r[1]))
    with gzip.open(out, "wt") as f:
        f.write("#chrom\tstart\tend\tsvtype\tvariation_id\tgene\n")
        f.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    print(f"wrote {out}: {len(rows)} ClinVar P/LP SV records")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-data", help="directory with pre-downloaded inputs (e.g. dv-rare-eval/data)")
    ap.add_argument("--with-reference", action="store_true", help="also fetch the 0.9 GB GRCh38 reference")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the committed small resources")
    a = ap.parse_args()
    L = a.local_data or ""
    loc = lambda *p: os.path.join(L, *p) if L else None  # noqa: E731
    os.makedirs(CACHE, exist_ok=True)

    mend = os.path.join(RES, "mendelian_genes.bed.gz")
    clin = os.path.join(RES, "clinvar_sv.tsv.gz")
    if a.rebuild or not os.path.exists(mend):
        build_mendelian(fetch("gencode", os.path.join(CACHE, "gencode.gtf.gz"), loc("gencode.v46.basic.annotation.gtf.gz")),
                        fetch("hpo_g2d", os.path.join(CACHE, "genes_to_disease.txt"), loc("genes_to_disease.txt")), mend)
    if a.rebuild or not os.path.exists(clin):
        build_clinvar(fetch("clinvar", os.path.join(CACHE, "variant_summary.txt.gz"), loc("sv", "variant_summary.txt.gz")), clin)
    fetch("difficult", os.path.join(CACHE, "difficult.bed.gz"), loc("GRCh38_alldifficultregions.bed.gz"))
    if a.with_reference:
        ref = os.path.join(CACHE, "GRCh38.fa.gz")
        base = loc("GCA_000001405.15_GRCh38_no_alt_analysis_set.fa.gz")
        fetch("ref", ref, base)
        for ext in (".fai", ".gzi"):
            if not os.path.exists(ref + ext):
                if base and os.path.exists(base + ext):
                    os.symlink(os.path.abspath(base + ext), ref + ext)
                else:
                    urllib.request.urlretrieve(URLS["ref"] + ext, ref + ext)
    print("resources ready in", RES)


if __name__ == "__main__":
    sys.exit(main())
