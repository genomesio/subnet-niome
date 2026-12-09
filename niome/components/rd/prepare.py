"""Build the rd reference bundle once (uc04sim step A, short-read track); its files are then pinned by sha256
(``PINS`` in component.py) and every validator must hold the same bytes.

    python3 -m niome.components.rd.prepare [--out resources/rd] [--print-pins]

Writes into --out:
  bundle/samples.json            eligible 1000 Genomes bases: run, population, super-population, sex, CRAM URL
                                 (children of trios excluded)
  bundle/natural_genotypes.json  every base's genotype at every catalogue point allele (1000 Genomes 30x calls)
  bundle/allele_populations.json carriers per allele per population (ancestry-plausible planting)
  giab/*.bed.gz                  GIAB v3.3 GRCh38 stratifications for the per-round stress windows (stress.py) and
                                 control regions (pools.py, Union/notinalldifficultregions)
  GRCh38.sr.mmi                  minimap2 2.28 short-read index of the pinned reference (made if missing)

Every remote read is of a frozen release (1000 Genomes high-coverage 2020, GIAB v3.3). The catalogue
(data/catalogue.tsv) is checked against the reference (rule A9) and against the panel regions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path

import pysam

from ...config import MINIMAP2, Paths
from .common import catalogue_units, is_sv, load_catalogue, log, retry, sha256_file, write_json
from .pools import EASY_FILE
from .stress import GIAB_BASE, giab_files

DATA = Path(__file__).parent / "data"
SOURCES = {
    "cram_url_template": "https://1000genomes.s3.amazonaws.com/1000G_2504_high_coverage/data/{run}/{sample}.final.cram",
    "sequence_index_url": "https://1000genomes.s3.amazonaws.com/1000G_2504_high_coverage/"
                          "1000G_2504_high_coverage.sequence.index",
    "ped_url": "https://1000genomes.s3.amazonaws.com/1000G_2504_high_coverage/additional_698_related/"
               "20130606_g1k_3202_samples_ped_population.txt",
    "genotype_vcf_url_template": "https://1000genomes.s3.amazonaws.com/1000G_2504_high_coverage/working/"
                                 "20201028_3202_raw_GT_with_annot/20201028_CCDG_14151_B01_GRM_WGS_2020-08-05_"
                                 "{chrom}.recalibrated_variants.vcf.gz",
}
BUNDLE_FILES = ("samples.json", "natural_genotypes.json", "allele_populations.json")


def fetch(url: str, dst: Path) -> Path:
    if not dst.exists():
        log("prepare", "download", url)
        tmp = dst.with_suffix(dst.suffix + ".part")
        data = retry(lambda: urllib.request.urlopen(url, timeout=600).read(), url)
        tmp.write_bytes(data)
        tmp.replace(dst)
    return dst


def load_samples(cache: Path) -> dict:
    idx = fetch(SOURCES["sequence_index_url"], cache / "sequence.index").read_text()
    ped = fetch(SOURCES["ped_url"], cache / "ped.txt").read_text()
    meta, child = {}, set()
    for l in ped.splitlines()[1:]:
        f = l.split()
        if len(f) >= 7:
            meta[f[1]] = {"sex": "male" if f[4] == "1" else "female", "population": f[5], "superpopulation": f[6]}
            if f[2] != "0" or f[3] != "0":
                child.add(f[1])
    samples, header = {}, None
    for l in idx.splitlines():
        if l.startswith("##"):
            continue
        f = l.split("\t")
        if l.startswith("#"):
            header = [x.lstrip("#") for x in f]
            continue
        row = dict(zip(header, f))
        s = row["SAMPLE_NAME"]
        if s in child or s not in meta:
            continue
        samples[s] = {"sample": s, "run": row["RUN_ID"], **meta[s],
                      "reads_url": SOURCES["cram_url_template"].format(run=row["RUN_ID"], sample=s)}
    return dict(sorted(samples.items()))


def natural_genotypes(catalogue, samples, cache: Path) -> dict:
    """Genotype of every base at every catalogue point allele, from the 1000 Genomes 30x call set."""
    out = {s: {} for s in samples}
    by_chrom = {}
    for a in catalogue:
        if not is_sv(a):
            by_chrom.setdefault(a["chrom"], []).append(a)
    for chrom, alleles in sorted(by_chrom.items()):
        def read():
            cwd = os.getcwd()
            os.chdir(cache)   # htslib caches the remote index here
            try:
                got = {}
                with pysam.VariantFile(SOURCES["genotype_vcf_url_template"].format(chrom=chrom)) as vf:
                    for a in alleles:
                        found = False
                        for rec in vf.fetch(chrom, a["pos"] - 1, a["pos"]):
                            if rec.pos != a["pos"] or rec.ref != a["ref"] or a["alt"] not in (rec.alts or ()):
                                continue
                            ai = rec.alts.index(a["alt"]) + 1
                            found = True
                            for s, smp in rec.samples.items():
                                gt = smp["GT"]
                                if s in out and gt and ai in gt:
                                    got.setdefault(s, {})[a["allele_id"]] = \
                                        "1/1" if sum(1 for x in gt if x == ai) == 2 else "0/1"
                        log("prepare", f"{a['allele_id']}: {'found' if found else 'not in call set'}")
                return got
            finally:
                os.chdir(cwd)
        for s, g in retry(read, f"natural genotypes {chrom}").items():
            out[s].update(g)
    return {s: dict(sorted(g.items())) for s, g in out.items()}


def check_catalogue(fa, catalogue, panel):
    bad = []
    for a in catalogue:
        refseq = fa.fetch(a["chrom"], a["pos"] - 1, a["pos"] - 1 + len(a["ref"])).upper()
        if refseq != a["ref"].upper():
            bad.append(f"{a['allele_id']} REF {a['ref']} but GRCh38 has {refseq}")
        last = a["end"] if is_sv(a) else a["pos"]
        if not any(r["chrom"] == a["chrom"] and r["start"] <= a["pos"] and last <= r["end"] for r in panel["panel"]):
            bad.append(f"{a['allele_id']} lies outside every panel region")
    if bad:
        raise SystemExit("catalogue fails rule A9:\n  " + "\n  ".join(bad))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m niome.components.rd.prepare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    paths = Paths()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(paths.reference), os.pardir, "rd"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--print-pins", action="store_true", help="only print the sha256 pins of an existing bundle")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    (out / "bundle").mkdir(parents=True, exist_ok=True)
    (out / "giab").mkdir(exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    if not a.print_pins:
        fa = pysam.FastaFile(paths.reference)
        catalogue = load_catalogue(DATA / "catalogue.tsv")
        panel = json.loads((DATA / "panel.json").read_text())
        check_catalogue(fa, catalogue, panel)
        log("prepare", f"catalogue: {len(catalogue)} alleles in {len(catalogue_units(catalogue))} units, REF checked")
        for f in giab_files() + [EASY_FILE]:
            fetch(GIAB_BASE + f, out / "giab" / os.path.basename(f))
        samples = load_samples(cache)
        write_json(out / "bundle" / "samples.json", samples)
        log("prepare", f"{len(samples)} eligible 1000 Genomes bases")
        nat = natural_genotypes(catalogue, samples, cache)
        write_json(out / "bundle" / "natural_genotypes.json", nat)
        pops = {}
        for s, g in sorted(nat.items()):
            for aid in g:
                pops.setdefault(aid, {}).setdefault(samples[s]["population"], 0)
                pops[aid][samples[s]["population"]] += 1
        write_json(out / "bundle" / "allele_populations.json", pops)
        mmi = out / "GRCh38.sr.mmi"
        if not mmi.exists():
            log("prepare", "minimap2 short-read index (about 2 minutes, 11 GB of memory)")
            part = Path(str(mmi) + ".part")
            subprocess.run([MINIMAP2, "-x", "sr", "-t", str(a.threads), "-d", str(part), paths.reference],
                           check=True, stderr=subprocess.DEVNULL)
            part.replace(mmi)
    pins = {f"bundle/{f}": sha256_file(out / "bundle" / f) for f in BUNDLE_FILES}
    pins.update({f"giab/{os.path.basename(f)}": sha256_file(out / "giab" / os.path.basename(f))
                 for f in giab_files() + [EASY_FILE]})
    pins["GRCh38.sr.mmi"] = sha256_file(out / "GRCh38.sr.mmi")
    print(json.dumps(pins, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
