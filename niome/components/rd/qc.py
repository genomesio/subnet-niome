"""Quality gates on a rendered patient (uc04sim step E, short-read track), run during ``build``.

E1 solvability      every planted allele has at least k_min supporting reads with MAPQ > 0; a homozygous or
                    hemizygous allele leaves at most one reference read, or under 10%. A stress site without
                    evidence is left out of scoring instead of failing the patient
E2 nothing else     outside the planted sites, the variant sites of the patient BAM match those of its control
   changed          BAM (same reads, no edits). Sites come from a read pileup (``pileup_sites``: SNVs and indels
                    with >= 3 reads and allele fraction >= 0.2) since bcftools is not a dependency
E3 read realism     insert size, MAPQ-0 fraction, soft-clip rate and duplicate rate stay close to the control BAM
E5 stress sites     a stress site where the control reads already show a variant near the tract is left out
E6 truth in paralog catalogue alleles the base's own reads carry that are missing from the short-read truth:
   genes            the base is replaced (patient fails) when the allele could change the diagnosis, else the
                    site is only left unscored

(E4 and E7 concern planted deletions, which the short-read track does not plant.)

Besides pass/fail, QC writes what ``evaluate`` needs so it never touches the control BAM:
  unscorable       allele ids left out of scoring (E1 at stress sites, E5)
  excluded_probes  probe sites where the base's own reads carry the allele (the truth is in doubt there)
  clean_stress     stress windows without a planted variant where the control reads show no variant within
                   the tract +-25 bp: a call there is a false call against the window's context
"""
from __future__ import annotations

import statistics
from pathlib import Path

import pysam

from .common import bed_regions, catalogue_units, is_sv, log, supports_alt, variant_span

MIN_READS, MIN_FRAC, MIN_MAPQ, MIN_BQ = 3, 0.2, 1, 13


def shows_ref(read, v) -> bool:
    pos0 = v["pos"] - 1
    pairs = {rp: q for q, rp in read.get_aligned_pairs(matches_only=True)}
    if len(v["ref"]) == 1 and len(v["alt"]) == 1:
        q = pairs.get(pos0)
        return q is not None and read.query_sequence[q] == v["ref"]
    span = range(pos0, pos0 + len(v["ref"]) + 1)
    return all(rp in pairs for rp in span) and all(pairs[b] - pairs[a] == 1 for a, b in zip(span, span[1:]))


def solvability(bam_path: Path, plan: dict, k_min: int, min_alt_frac_hom: float = 0.9):
    out = {}
    with pysam.AlignmentFile(str(bam_path)) as bam:
        for p in plan["planted"]:
            for v in p["variants"]:
                n = ref_reads = 0
                slack = 10 + (v["tract"][1] - v["tract"][0] + 1 if v.get("tract") else 0)
                for r in bam.fetch(v["chrom"], max(0, v["pos"] - 200), v["pos"] + 200):
                    if r.is_secondary or r.is_supplementary or r.is_duplicate or r.mapping_quality == 0:
                        continue
                    alt = bool(supports_alt(r, v["pos"], v["ref"], v["alt"], slack))
                    n += alt
                    if not alt and r.reference_start < v["pos"] - 1 and r.reference_end > v["pos"] + len(v["ref"]):
                        ref_reads += bool(shows_ref(r, v))
                rec = {"supporting_reads": n, "reference_reads": ref_reads, "pass": n >= k_min}
                if p.get("vaf", 0) >= 1.0 and ref_reads >= 2 and n / (n + ref_reads) < min_alt_frac_hom:
                    rec["pass"] = False
                    rec["hom_alt_fraction"] = round(n / (n + ref_reads), 3)
                out[v["allele_id"]] = rec
    return out


def pileup_sites(bam_path: Path, regions, fa) -> dict:
    """{(chrom, pos 1-based, kind): "het" | "hom"} for SNVs (kind = alt base) and indels (kind = "I<n>"/"D<n>",
    pos = the base before) supported by >= MIN_READS reads at allele fraction >= MIN_FRAC."""
    out = {}
    keep = lambda r: not (r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_unmapped  # noqa: E731
                          or r.mapping_quality < MIN_MAPQ)
    with pysam.AlignmentFile(str(bam_path)) as bam:
        for chrom, s, e, _ in regions:
            cov = bam.count_coverage(chrom, s, e, quality_threshold=MIN_BQ, read_callback=keep)
            ref = fa.fetch(chrom, s, e).upper()
            for i in range(e - s):
                depth = cov[0][i] + cov[1][i] + cov[2][i] + cov[3][i]
                if depth < MIN_READS:
                    continue
                for b, base in enumerate("ACGT"):
                    if base != ref[i] and cov[b][i] >= MIN_READS and cov[b][i] / depth >= MIN_FRAC:
                        out[(chrom, s + i + 1, base)] = "hom" if cov[b][i] / depth >= 0.8 else "het"
            indels = {}
            for r in bam.fetch(chrom, s, e):
                if not keep(r):
                    continue
                p = r.reference_start
                for op, ln in r.cigartuples or ():
                    if op in (1, 2) and s <= p < e:
                        k = (chrom, p, ("I" if op == 1 else "D") + str(ln))
                        indels[k] = indels.get(k, 0) + 1
                    if op in (0, 2, 3, 7, 8):
                        p += ln
            for k, n in indels.items():
                d = max(1, cov[0][k[1] - 1 - s] + cov[1][k[1] - 1 - s] + cov[2][k[1] - 1 - s] + cov[3][k[1] - 1 - s]) \
                    if 0 <= k[1] - 1 - s < e - s else n
                if n >= MIN_READS and n / max(d, n) >= MIN_FRAC:
                    out[k] = "hom" if n / max(d, n) >= 0.8 else "het"
    return out


def read_stats(bam_path: Path, regions):
    ins, mq0, n, clipped, dup = [], 0, 0, 0, 0
    with pysam.AlignmentFile(str(bam_path)) as bam:
        for chrom, s, e, _ in regions:
            for r in bam.fetch(chrom, s, e):
                if r.is_secondary or r.is_supplementary or r.is_unmapped:
                    continue
                n += 1
                mq0 += r.mapping_quality == 0
                dup += r.is_duplicate
                if r.cigartuples and any(op == 4 for op, _ in r.cigartuples):
                    clipped += 1
                if r.is_proper_pair and r.template_length > 0:
                    ins.append(r.template_length)
    return {"reads": n, "insert_median": statistics.median(ins) if ins else 0, "mapq0_frac": mq0 / max(1, n),
            "softclip_frac": clipped / max(1, n), "dup_frac": dup / max(1, n)}


def base_allele_reads(control_bam: Path, row: dict) -> tuple[int, int]:
    """(reads with the allele, reads at the site) in the base's own reads, MAPQ >= 20 (supplementary alignments
    count: a read covering the site twice comes from a duplicated copy, part of the base genome)."""
    if not Path(control_bam).exists() or row["alt"].startswith("<"):
        return 0, 0
    pos0, ref, alt = int(row["pos"]) - 1, row["ref"].upper(), row["alt"].upper()
    n = tot = 0
    with pysam.AlignmentFile(str(control_bam)) as bam:
        for col in bam.pileup(row["chrom"], pos0, pos0 + 1, truncate=True, min_base_quality=0, min_mapping_quality=20,
                              ignore_orphans=False, stepper="nofilter"):
            for pr in col.pileups:
                if pr.alignment.query_sequence is None or pr.alignment.is_secondary:
                    continue
                tot += 1
                if len(ref) == len(alt) == 1:
                    n += (not pr.is_del and not pr.is_refskip and
                          pr.alignment.query_sequence[pr.query_position].upper() == alt)
                else:
                    n += pr.indel == len(alt) - len(ref)
    return n, tot


def qc_patient(cfg: dict, plan: dict, bam: Path, ctrl: Path, regions_bed: Path, catalogue: list[dict],
               truth_sites: set, stress_windows: list[dict], fa) -> dict:
    """One patient's gates. Returns {pass, reasons, E1, E2, E3, unscorable, excluded_probes, clean_stress}."""
    q = cfg["qc"]
    regions = bed_regions(regions_bed)
    reasons = []
    e1 = solvability(bam, plan, q["k_min_reads"], q["e1_min_alt_fraction_hom"])
    stress_ids = {v["allele_id"] for p in plan["planted"] if p["role"] == "stress" for v in p["variants"]}
    unscorable = {}
    for a in sorted(stress_ids & set(e1)):
        if not e1[a]["pass"]:
            unscorable[a] = "E1: too little read evidence at a stress site"
            e1[a]["pass"] = True
    reasons += [f"E1: {a} has {v['supporting_reads']} supporting reads" if "hom_alt_fraction" not in v
                else f"E1: homozygous {a} has only {v['supporting_reads']} alt and {v['reference_reads']} reference reads"
                for a, v in e1.items() if not v["pass"]]

    spans = [(v["chrom"],) + variant_span(v) for p in plan["planted"] for v in p["variants"]]
    ex = q["e2_exclusion_bp"]
    a = pileup_sites(bam, regions, fa)
    b = pileup_sites(ctrl, regions, fa)
    near = lambda k: any(k[0] == c and s0 - ex <= k[1] <= e0 + ex for c, s0, e0 in spans)  # noqa: E731
    disc = sorted(k for k in set(a) | set(b) if not near(k) and a.get(k) != b.get(k))
    e2 = {"discordant_sites": len(disc), "examples": [f"{k[0]}:{k[1]}:{k[2]}" for k in disc[:10]]}
    if len(disc) > q["e2_max_discordant_sites"]:
        reasons.append(f"E2: {len(disc)} variant sites changed outside planted sites")

    # E5 and the clean stress windows (false-call sites)
    def base_varies(chrom, lo, hi):
        return next((k for k in b if k[0] == chrom and lo - 25 <= k[1] <= hi + 25), None)
    planted_tracts = set()
    for p in plan["planted"]:
        if p["role"] != "stress":
            continue
        for v in p["variants"]:
            lo, hi = v.get("tract", [v["pos"], v["pos"]])
            planted_tracts.add((v["chrom"], lo))
            hit = base_varies(v["chrom"], lo, hi)
            if hit and v["allele_id"] not in unscorable:
                unscorable[v["allele_id"]] = f"E5: the base varies near the stress site ({hit[0]}:{hit[1]})"
    clean = []
    for w in stress_windows:
        if (w["chrom"], w["feature_start"]) in planted_tracts:
            continue
        if base_varies(w["chrom"], w["feature_start"], w["feature_end"]) is None:
            clean.append({"name": w["name"], "context": w["context"], "chrom": w["chrom"],
                          "start": w["feature_start"] - 25, "end": w["feature_end"] + 25})

    # E6: catalogue alleles the base's own reads carry must be in the truth
    cat_gene = {x["allele_id"]: x["gene"] for x in catalogue}
    planted_genes = set()
    for p in plan["planted"]:
        if p["role"] != "causal":
            continue
        for v in p["variants"]:
            if v["allele_id"] in cat_gene:
                planted_genes.add(cat_gene[v["allele_id"]])
            else:
                planted_genes |= {g for r in cfg["regions"]["panel"] if r["chrom"] == v["chrom"]
                                  and r["start"] <= v["pos"] <= r["end"] for g in r["genes"].split(",")}
    e6_unscored, unit_unscored = [], set()
    for uid, members in catalogue_units(catalogue).items():
        if any(is_sv(m) for m in members):
            continue
        if all((m["chrom"], int(m["pos"]), m["ref"].upper(), m["alt"].upper()) in truth_sites for m in members):
            continue
        counts = [base_allele_reads(ctrl, m) for m in members]
        if not all(n >= 3 for n, _ in counts):
            continue
        frac = min(n / max(1, t) for n, t in counts)
        if frac < 0.2:
            e6_unscored.append(f"{uid} ({frac:.2f})")
            unit_unscored |= {m["allele_id"] for m in members}
            continue
        if members[0]["gene"] in planted_genes or members[0].get("inheritance") != "AR" or frac >= 0.8:
            reasons.append(f"E6: the base's own reads carry {uid} (fraction {frac:.2f}), missing from the "
                           "short-read truth, in a gene where it could change the diagnosis")
        else:
            e6_unscored.append(f"{uid} ({frac:.2f})")
            unit_unscored |= {m["allele_id"] for m in members}

    # probe sites the base's own reads carry: not scored as false alarms
    cat = {x["allele_id"]: x for x in catalogue}
    excluded = sorted({pr["allele_id"] for pr in plan["probes"] + plan.get("sham_sites", [])
                       if pr["allele_id"] in cat and base_allele_reads(ctrl, cat[pr["allele_id"]])[0] >= 3}
                      | (unit_unscored & {pr["allele_id"] for pr in plan["probes"]}))

    sa, sb = read_stats(bam, regions), read_stats(ctrl, regions)
    for k in ("insert_median", "mapq0_frac", "softclip_frac", "dup_frac"):
        base = max(abs(sb[k]), 0.01 if k.endswith("frac") else 1)
        if abs(sa[k] - sb[k]) / base > q["e3_max_relative_change"]:
            reasons.append(f"E3: {k} {sa[k]:.3f} vs control {sb[k]:.3f}")
    rec = {"pass": not reasons, "reasons": reasons, "E1": e1, "E2": e2, "E3": {"patient": sa, "control": sb},
           "E6_unscored": e6_unscored, "unscorable": dict(sorted(unscorable.items())),
           "excluded_probes": excluded, "clean_stress": clean}
    log("qc", plan["patient"], "PASS" if not reasons else "FAIL: " + "; ".join(reasons))
    return rec
