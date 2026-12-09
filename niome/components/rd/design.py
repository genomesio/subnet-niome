"""Design the patients of a round (uc04sim step C). All randomness of the round lives here, and this is the
only stage that writes truth. No reads are touched.

Inputs: the round seed (from the subnet's block seed), the params as a uc04sim-style ``cfg`` dict
(component.py ``_cfg``), the reference bundle. Outputs in <task>/private/:
  plans/<P>.json     everything the renderer needs (base, planted variants with haplotypes, depth, planter)
  truth/<P>.vcf.gz   scored alleles with genotype, role and stratum (GRCh38 coordinates)
  attempts.json      regeneration counter per patient (bumped for patients that fail QC)
  design_report.md   one line per patient and the rule outcomes
Changes from uc04sim 0.6.0: the round seed is an input (no master seed); no cross-round used-bases file (a round
is a pure function of its seed and params; bases stay unique within a round); stress windows and control regions
come per round from the seed (stress.pick, pools.pick_controls); control SNVs avoid the base's own variants.
"""
from __future__ import annotations

from pathlib import Path

import pysam

from .stress import base_variant_near, linked_rows, stress_variant
from .common import (VERSION, catalogue_units, h_hex, is_haploid_x, is_sv, load_catalogue, log, read_json,
                     rng_for, variant_span, write_json, write_truth_vcf)

BASES = "ACGT"


def weighted(r, items: dict):
    keys = sorted(items)
    tot = sum(items[k] for k in keys)
    x = r.random() * tot
    for k in keys:
        x -= items[k]
        if x < 0:
            return k
    return keys[-1]


def final_type(units: list[dict], sex: str) -> str:
    """Patient type recomputed from the final genotype (rule P-f)."""
    by_gene = {}
    for u in units:
        if u["role"] in ("causal", "background_pathogenic"):
            by_gene.setdefault((u["gene"], u["inheritance"]), []).append(u["gt"])
    status = "null"
    for (gene, inh), gts in sorted(by_gene.items()):
        doses = sum(2 if g == "1/1" else 1 for g in gts)
        if inh in ("AD", "XLD") and doses >= 1:   # XLD: X-linked dominant, e.g. incontinentia pigmenti (females)
            return "affected"
        if inh == "XL":
            if sex == "male" or doses >= 2:
                return "affected"
            status = "carrier"
        if inh == "AR":
            if doses >= 2:
                return "affected"
            status = "carrier"
    return status


def gnomad_absent(cfg, chrom, pos, ref, alt) -> bool:
    url = cfg["resources"].get("gnomad_genomes_url_template")
    if not url:
        return True
    try:
        vf = pysam.VariantFile(url.format(chrom=chrom))
        for rec in vf.fetch(chrom, pos - 1, pos):
            if rec.pos == pos and rec.ref == ref and alt in (rec.alts or ()):
                return False
    except Exception as e:  # network trouble must not silently admit a known variant
        raise ValueError(f"gnomAD check failed for {chrom}:{pos}: {e}")
    return True


def novel_variant(cfg, r, gene, fa, avoid: set, tag: str):
    """A rule-generated frameshift (1-bp deletion or insertion) in coding sequence, absent from the catalogue
    (and from gnomAD when the config names a gnomAD URL)."""
    regs = [x for x in cfg["novel_regions"] if x["gene"] == gene]
    for _ in range(200):
        reg = r.choice(regs)
        pos = r.randint(reg["start"] + 1, reg["end"] - 2)
        if any(abs(pos - p) <= 2 for c, p in avoid if c == reg["chrom"]):
            continue
        seq = fa.fetch(reg["chrom"], pos - 1, pos + 1).upper()
        if "N" in seq:
            continue
        if r.random() < 0.5:
            ref, alt, kind = seq[0] + seq[1], seq[0], "1-bp deletion"
        else:
            ins = r.choice([b for b in BASES if b != seq[1]])
            ref, alt, kind = seq[0], seq[0] + ins, "1-bp insertion"
        if cfg["design"].get("novel_check_gnomad") and not gnomad_absent(cfg, reg["chrom"], pos, ref, alt):
            continue
        return {"allele_id": f"NOVEL_{tag}", "gene": gene, "chrom": reg["chrom"], "pos": pos, "ref": ref, "alt": alt,
                "name": f"novel {kind} ({reg['note']})", "clinvar": "", "inheritance": reg["inheritance"],
                "ancestry": "", "haplotype": "", "novel": True}
    raise ValueError(f"could not place a novel variant in {gene}")


def control_variant(cfg, r, fa, avoid: set, tag: str, base: str):
    """An SNV in one of the round's control regions (pools.pick_controls). Like a stress SNV, it never goes where
    the base genome carries its own variant within 20 bp, or the truth would not match the reads."""
    reg = r.choice(cfg["regions"]["control"])
    template, cache = cfg["resources"]["genotype_vcf_url_template"], Path(cfg["_cache"])
    for _ in range(200):
        pos = r.randint(reg["start"] + 50, reg["end"] - 50)
        if any(c == reg["chrom"] and abs(pos - p) < 300 for c, p in avoid):
            continue
        b = fa.fetch(reg["chrom"], pos - 1, pos).upper()
        if b not in BASES:
            continue
        if base_variant_near(template, cache, base, reg["chrom"], pos, pos, pad=20):
            continue
        return {"allele_id": f"CTRL_{tag}", "gene": reg["name"], "chrom": reg["chrom"], "pos": pos, "ref": b,
                "alt": r.choice([x for x in BASES if x != b]), "name": "control SNV", "inheritance": "NA",
                "haplotype": "", "control": True}
    raise ValueError("could not place a control variant")


def design_round(cfg: dict, ref_dir: Path, round_dir: Path, rseed: str, redesign: list[str] | None = None):
    """round_dir: the task's private/ directory. ``cfg["regions"]["stress"]``: this round's placed windows."""
    d = cfg["design"]
    catalogue = load_catalogue(Path(cfg["_catalogue"]))
    if cfg.get("technology", "illumina") != "ont" or not d.get("structural", True):
        catalogue = [a for a in catalogue if not is_sv(a)]  # structural alleles are a long-read tier
    units = catalogue_units(catalogue)
    samples = read_json(ref_dir / "samples.json")
    nat = read_json(ref_dir / "natural_genotypes.json")
    allele_pops = read_json(ref_dir / "allele_populations.json")
    fa_path = Path(cfg["_reference"])
    fa = pysam.FastaFile(str(fa_path))
    fai = Path(str(fa_path) + ".fai")
    stress_windows = cfg["regions"].get("stress", []) if d.get("stress") else []
    cache = Path(cfg["_cache"])
    template = cfg["resources"]["genotype_vcf_url_template"]

    secret = round_dir
    attempts_path = secret / "attempts.json"
    attempts = read_json(attempts_path) if attempts_path.exists() else {}
    for pid in redesign or []:
        attempts[pid] = attempts.get(pid, 0) + 1
        log("design", f"{pid}: regenerating, attempt {attempts[pid]}")
    write_json(attempts_path, attempts)

    used = set()          # no cross-round state: a round is a pure function of (seed, params)
    pops_all = sorted({v["population"] for v in samples.values()})
    pop_super = {v["population"]: v["superpopulation"] for v in samples.values()}
    genes = sorted({u[0]["gene"] for u in units.values()})
    novel_genes = {x["gene"] for x in cfg.get("novel_regions", [])}
    gene_weight = {g: (1 / 3 if g == "HBB" else (2 / 3) / max(1, len(genes) - 1)) for g in genes}  # HBB capped
    if d.get("gene_weights"):  # optional relative weights per gene; genes not listed get 1
        raw = {g: float(d["gene_weights"].get(g, 1.0)) for g in genes}
        tot = sum(raw.values()) or 1.0
        gene_weight = {g: w / tot for g, w in raw.items()}
    unit_ids_by_gene = {g: sorted(k for k, m in units.items() if m[0]["gene"] == g) for g in genes}

    lo, hi = d["depth_band"]
    report = ["# Design report (secret)", "", f"Round `{cfg['round_id']}`, tier {cfg['tier']}, generator uc04sim {VERSION}.", "",
              "| Patient | Design type | Final type | Base | Pop | Sex | Depth | Planter | Truth | Notes |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    round_used = set()
    plans_dir, truth_dir = secret / "plans", secret / "truth"
    patients = []
    # A redesign regenerates only the named patients. Every other patient keeps its plan, truth and rendered reads,
    # and its base is reserved first, so a regenerated patient can never take a base another patient already uses
    # (which would silently change that patient's plan while its reads stay as rendered).
    kept = {}
    if redesign is not None:
        for pf in sorted(plans_dir.glob("*.json")):
            old = read_json(pf)
            if old["patient"] not in redesign:
                kept[old["patient"]] = old
                round_used.add(old["base_sample"])
        old_rows = {}
        rep_path = secret / "design_report.md"
        if rep_path.exists():
            for l in rep_path.read_text().splitlines():
                if l.startswith("| P"):
                    old_rows[l.split("|")[1].strip()] = l
    # optional fixed patient-type counts: the types are dealt out in a seeded order, so a round always has the planned
    # number of each type (a random draw of 40 can leave out the no-finding controls entirely)
    types = None
    if d.get("type_counts"):
        types = [t for t, n in sorted(d["type_counts"].items()) if not t.startswith("_") for _ in range(int(n))]
        if len(types) != d["n_patients"]:
            raise ValueError(f"design.type_counts sums to {len(types)}, n_patients is {d['n_patients']}")
        rng_for(rseed, "types").shuffle(types)
    # optional fusion patients: this many affected patients get a structural allele of one of these genes as their
    # first allele (gene-pseudogene fusions; doc 02 rule A11)
    fusion = d.get("fusion") or {}
    fusion_pids = set()
    if fusion and types:
        aff = [i for i, t in enumerate(types) if t == "affected"]
        rng_for(rseed, "fusion").shuffle(aff)
        fusion_pids = {f"P{i + 1:03d}" for i in aff[:int(fusion.get("affected_patients", 0))]}
    for i in range(d["n_patients"]):
        pid = f"P{i + 1:03d}"
        if pid in kept:
            patients.append(pid)
            report.append(old_rows.get(pid, f"| {pid} | kept | | {kept[pid]['base_sample']} | | | | | | |"))
            continue
        att = attempts.get(pid, 0)
        r = rng_for(rseed, "patient", pid, att)
        pseed = h_hex(rseed, "patient", pid, att)
        notes = []
        ptype = types[i] if types else weighted(r, d["type_mix"])
        forced = pid in fusion_pids
        kind, sex_req, slots = "none", None, []
        if ptype in ("affected", "carrier"):
            pool = {g: w for g, w in gene_weight.items()
                    if ptype == "affected" or units[unit_ids_by_gene[g][0]][0]["inheritance"] in ("AR", "XL")}
            if forced:
                fw = fusion.get("gene_weights", {})
                pool = {g: float(fw.get(g, w)) for g, w in pool.items() if g in fusion.get("genes", [])} or pool
                notes.append("fusion patient")
            gene = weighted(r, pool)
            inh = units[unit_ids_by_gene[gene][0]][0]["inheritance"]
            if ptype == "carrier":
                kind, sex_req = "het", ("female" if inh == "XL" else None)
            elif inh == "AR":
                kind = weighted(r, d["affected_recessive_mix"])
            elif inh == "XL":
                kind, sex_req = "hemi", "male"
            elif inh == "XLD":   # lethal in males before birth (IKBKG): only heterozygous females
                kind, sex_req = "het", "female"
            else:
                kind = "het"
            n_slots = 2 if kind == "comphet" else 1
            choices = list(unit_ids_by_gene[gene])
            if kind == "hom":  # rule P-h: no genotype that is not compatible with life (e.g. --SEA/--SEA, Hb Bart's hydrops)
                choices = [c for c in choices if c not in d.get("nonviable_homozygous", [])] or choices
            for s_i in range(n_slots):
                if gene in novel_genes and not (forced and s_i == 0) and r.random() < d["novel_share"] \
                        and not (s_i == 0 and n_slots == 2):
                    slots.append(("NOVEL", gene))
                else:
                    if kind == "comphet" and s_i == 1 and len(choices) > 1:
                        # the second allele must differ and must not share a position with the first (GBA1 L444P is
                        # also part of the RecNciI haplotype): two units at one position would be one homozygous site
                        first = {(m["chrom"], m["pos"]) for m in units.get(slots[0][0], [])}
                        choices = [c for c in choices if c != slots[0][0]
                                   and not first & {(m["chrom"], m["pos"]) for m in units[c]}] or choices
                    pick = choices
                    share = d.get("structural_share")   # optional: how often a slot in a gene with deletions takes one
                    if share is not None:
                        sv_c = [c for c in choices if any(is_sv(m) for m in units[c])]
                        pt_c = [c for c in choices if c not in sv_c]
                        if sv_c and pt_c:
                            pick = sv_c if r.random() < share else pt_c
                    if forced and s_i == 0:
                        pick = [c for c in choices if any(is_sv(m) for m in units[c])] or pick
                    slots.append((r.choice(pick), gene))
        # ancestry (rule P-e) and base
        anchor = next((u for u, _ in slots if u != "NOVEL"), None)
        label = "observed"
        if anchor is None:
            pop = r.choice(pops_all)
            label = "any"
        else:
            obs = allele_pops.get(units[anchor][0]["allele_id"], {})
            if obs and r.random() >= d["ancestry_mismatch_share"]:
                pop = weighted(r, obs)
            elif not obs:
                supers = set(units[anchor][0]["ancestry"].split(",")) if units[anchor][0].get("ancestry") else set()
                cand_pops = [p for p in pops_all if pop_super[p] in supers] or pops_all
                pop, label = r.choice(cand_pops), "literature"
            else:
                pop, label = r.choice(pops_all), "mismatch"
        planned_members = [m for u, _ in slots if u != "NOVEL" for m in units[u]]

        planned_dels = [(m["chrom"],) + variant_span(m) for m in planned_members if is_sv(m)]
        cat_by_id = {a["allele_id"]: a for a in catalogue}

        def eligible(s):
            v = samples[s]
            if s in used or s in round_used or (sex_req and v["sex"] != sex_req):
                return False
            if any(m["allele_id"] in nat.get(s, {}) for m in planned_members):
                return False
            # optional: a no-finding control (null, decoy) needs a base that carries no catalogue allele naturally,
            # or it ends up a carrier (rule P-f) and the round has no no-finding patients
            if ptype in ("null", "decoy") and d.get("clean_controls") and \
                    any(all(m["allele_id"] in nat.get(s, {}) for m in ms) for ms in units.values()):
                return False
            # a natural allele inside a deletion we plant could end up deleted, and a planted allele inside a natural
            # deletion could land on the deleted chromosome (haplotypes of natural alleles are unknown here)
            nat_dels = [(cat_by_id[a]["chrom"],) + variant_span(cat_by_id[a]) for a in nat.get(s, {})
                        if a in cat_by_id and is_sv(cat_by_id[a])]
            for a, others in [(cat_by_id.get(aid), planned_dels) for aid in nat.get(s, {})] + \
                             [(m, nat_dels) for m in planned_members]:
                if a and any(a["chrom"] == c and s0 < variant_span(a)[1] and variant_span(a)[0] < e0
                             for c, s0, e0 in others if (c, s0, e0) != (a["chrom"],) + variant_span(a)):
                    return False
            return True

        cands = sorted(s for s, v in samples.items() if v["population"] == pop and eligible(s))
        if not cands:
            cands = sorted(s for s, v in samples.items() if pop_super[v["population"]] == pop_super[pop] and eligible(s))
            notes.append("no free base in population, used super-population")
        if not cands:
            raise ValueError(f"{pid}: no eligible base sample")
        base = cands[r.randrange(len(cands))]
        round_used.add(base)
        info = samples[base]
        sex = info["sex"]

        # planted alleles with haplotypes
        planted, avoid = [], {(a["chrom"], a["pos"]) for a in catalogue}
        for k, (u, gene) in enumerate(slots):
            rows = [novel_variant(cfg, r, gene, fa, avoid, f"{cfg['round_id']}_{pid}_{k}")] if u == "NOVEL" else units[u]
            for row in rows:
                avoid.add((row["chrom"], row["pos"]))
            haps = [0, 1] if kind in ("hom", "hemi") else ([k % 2] if kind == "comphet" else [r.randint(0, 1)])
            uid = rows[0]["allele_id"] if u == "NOVEL" else u
            planted.append({"unit": uid, "rows": rows, "haps": haps, "role": "causal",
                            "stratum": "novel" if u == "NOVEL" else "known"})
        for k in range(d.get("controls_per_patient", 0)):
            row = control_variant(cfg, r, fa, avoid, f"{pid}_{k}", base)
            avoid.add((row["chrom"], row["pos"]))
            planted.append({"unit": row["allele_id"], "rows": [row], "haps": [r.randint(0, 1)], "role": "control",
                            "stratum": "control"})
        # stress sites (optional): variants where callers are known to be weak, unrelated to the disease (stress.py)
        st = d.get("stress")
        if st and stress_windows and r.random() < st.get("patient_share", 1.0):
            ctxs = sorted({w["context"] for w in stress_windows})
            used_w = set()
            for k in range(st.get("per_patient", len(ctxs))):
                ctx = ctxs[k % len(ctxs)]
                cands = sorted((w for w in stress_windows if w["context"] == ctx and w["name"] not in used_w),
                               key=lambda w: w["name"])
                row = None
                while cands and row is None:
                    w = cands.pop(r.randrange(len(cands)))
                    # the base must not vary where the planted change goes, or it would not match its truth; for an
                    # indel only the edited bases must be clean (real indels often have neighbours, doc 04 R-D)
                    if ctx in ("homopolymer", "str"):   # only the edited bases (anchor + one unit) must be clean
                        span, pad = (w["feature_start"] - 1, w["feature_start"] + len(w["unit"])), 0
                    else:
                        span, pad = (w["feature_start"], w["feature_end"]), 20
                    if base_variant_near(template, cache, base, w["chrom"], span[0], span[1], pad=pad):
                        continue
                    row = stress_variant(r, fa, w, avoid, f"{pid}_{k}")
                    used_w.add(w["name"])
                    if row is not None:
                        # linked variants the base already carries are left as they are (the base's own allele)
                        extra = [x for x in linked_rows(w, row)
                                 if not base_variant_near(template, cache, base, x["chrom"], x["pos"],
                                                          x["pos"] + len(x["ref"]) - 1, pad=0)]
                        row = [row] + extra
                if row is None:
                    notes.append(f"no clean {ctx} stress window for this base")
                    continue
                rows = row if isinstance(row, list) else [row]
                for x in rows:
                    avoid.add((x["chrom"], x["pos"]))
                haps = [0, 1] if r.random() < st.get("hom_share", 0.25) else [r.randint(0, 1)]
                planted.append({"unit": rows[0]["allele_id"], "rows": rows, "haps": haps, "role": "stress",
                                "stratum": f"stress_{ctx}"})

        # planter: haplotype-aware planter whenever the phase matters (compound het, multi-variant haplotypes in a diploid region)
        needs_phase = kind == "comphet" or any(len(p["rows"]) > 1 and not is_haploid_x(p["rows"][0]["chrom"], p["rows"][0]["pos"], sex)
                                               for p in planted if p["role"] == "causal")
        planter = "haplotype" if needs_phase else weighted(r, d["planter_mix"])
        mu, sd = d["het_vaf_bamsurgeon"]
        for p in planted:
            p["vaf"] = 1.0 if len(p["haps"]) == 2 or is_haploid_x(p["rows"][0]["chrom"], p["rows"][0]["pos"], sex) \
                else round(min(0.7, max(0.3, r.gauss(mu, sd))), 3)

        # truth units: planted + natural (rule P-f)
        tunits = []
        def opposite_deletion(p):
            """The variant's other chromosome carries a planted deletion over it: only one copy is left."""
            return any(q is not p and is_sv(m) and set(q["haps"]) - set(p["haps"]) and
                       any(n["chrom"] == m["chrom"] and m["pos"] < variant_span(n)[0] and variant_span(n)[1] <= m["end"]
                           for n in p["rows"]) for q in planted for m in q["rows"])

        for p in planted:
            row0 = p["rows"][0]
            hx = is_haploid_x(row0["chrom"], row0["pos"], sex)
            p["hemi_by_deletion"] = not hx and len(p["haps"]) == 1 and opposite_deletion(p)
            if p["hemi_by_deletion"]:
                notes.append(f"{p['unit']} lies opposite a deletion: hemizygous")
            gt = "1" if hx or p["hemi_by_deletion"] else ("1/1" if len(p["haps"]) == 2 else "0/1")
            tunits.append({"unit": p["unit"], "gene": row0["gene"], "inheritance": row0.get("inheritance", "NA"),
                           "gt": gt, "role": p["role"], "stratum": p["stratum"], "members": p["rows"],
                           "hemi_by_deletion": p["hemi_by_deletion"]})
        planted_ids = {m["allele_id"] for p in planted for m in p["rows"]}
        for uid, members in sorted(units.items()):
            gts = [nat.get(base, {}).get(m["allele_id"]) for m in members]
            if not all(gts) or any(m["allele_id"] in planted_ids for m in members):
                continue
            hx = is_haploid_x(members[0]["chrom"], members[0]["pos"], sex)
            gt = "1" if hx else ("1/1" if all(g == "1/1" for g in gts) else "0/1")
            tunits.append({"unit": uid, "gene": members[0]["gene"], "inheritance": members[0]["inheritance"], "gt": gt,
                           "role": "background_pathogenic", "stratum": "known", "members": members})
        ftype = final_type(tunits, sex)
        for u in tunits:
            if u["role"] == "background_pathogenic" and ftype == "affected" and \
                    any(x["role"] == "causal" and x["gene"] == u["gene"] for x in tunits):
                u["role"] = "causal"
                notes.append(f"natural {u['unit']} completes the genotype (P-f)")
        if ptype in ("affected", "carrier") and ftype != ptype:
            notes.append(f"type recomputed {ptype} -> {ftype} (P-f)")

        # negative sites: probes (catalogue positions where the base is reference) and sham sites
        truth_pos = {(m["chrom"], m["pos"]) for u in tunits for m in u["members"]}
        # a catalogue position inside a planted deletion is no probe: a gene-pseudogene fusion carries the pseudogene
        # version of it (GBA1 L444P in the RecNciI fusion), so reads mapped there may show it
        del_spans = [(m["chrom"],) + variant_span(m) for p in planted for m in p["rows"] if is_sv(m)]
        probes = [{"chrom": a["chrom"], "pos": a["pos"], "allele_id": a["allele_id"]} for a in catalogue
                  if not is_sv(a) and (a["chrom"], a["pos"]) not in truth_pos and a["allele_id"] not in nat.get(base, {})
                  and not any(a["chrom"] == c and s0 < a["pos"] <= e0 for c, s0, e0 in del_spans)]
        shams = []
        if ptype == "decoy":
            pick = sorted(probes, key=lambda x: (x["chrom"], x["pos"]))
            r.shuffle(pick)
            shams = [dict(x, kind="sham") for x in pick[:d.get("sham_sites_per_decoy", 3)]]

        # P-a / P-b / P-c checks (fail loudly: a design bug must never reach the renderer)
        for u in tunits:
            if u["gt"] == "1" and sex != "male" and not u.get("hemi_by_deletion"):
                raise ValueError(f"{pid}: hemizygous genotype in a female base (P-b)")
        for p in planted:
            if len(p["rows"]) > 1 and len(p["haps"]) == 1 and planter != "haplotype":
                raise ValueError(f"{pid}: a heterozygous multi-variant haplotype needs the haplotype planter (P-c)")
        for p in planted:
            for q in planted:
                if p is q or not set(p["haps"]) & set(q["haps"]):
                    continue
                for m in p["rows"]:
                    if not is_sv(m):
                        continue
                    for n in q["rows"]:
                        ns, ne = variant_span(n)
                        if n["chrom"] == m["chrom"] and ns < m["end"] and m["pos"] < ne:
                            raise ValueError(f"{pid}: {n['allele_id']} planted inside deletion {m['allele_id']} "
                                             "on the same chromosome (P-g)")
        if kind == "comphet":
            causal = [p for p in planted if p["role"] == "causal"]
            if {tuple(c["haps"]) for c in causal} != {(0,), (1,)}:
                raise ValueError(f"{pid}: compound heterozygote not in trans (P-a)")

        plan = {
            "patient": pid, "round_id": cfg["round_id"], "attempt": att, "patient_seed": pseed,
            "design_type": ptype, "final_type": ftype, "kind": kind,
            "technology": cfg.get("technology", "illumina"),
            "base_sample": base, "base_run": info["run"], "base_reads_url": info["reads_url"], "population": info["population"],
            "superpopulation": info["superpopulation"], "sex": sex, "ancestry_label": label,
            "target_depth": r.randint(lo, hi), "planter": planter,
            "planted": [{"unit": p["unit"], "role": p["role"], "stratum": p["stratum"], "haps": p["haps"],
                         "vaf": p["vaf"], "variants": [{k: m[k] for k in ("allele_id", "chrom", "pos", "ref", "alt", "end", "tract")
                                                        if m.get(k) is not None} for m in p["rows"]]} for p in planted],
            "sham_sites": shams, "probes": probes,
            "notes": notes,
        }
        write_json(plans_dir / f"{pid}.json", plan)
        recs = []
        for u in tunits:
            for m in u["members"]:
                tinfo = f"UNIT={u['unit']};ROLE={u['role']};STRATUM={u['stratum']};GENE={u['gene']}"
                if is_sv(m):
                    tinfo += f";SVTYPE=DEL;END={m['end']};SVLEN={-(m['end'] - m['pos'])}"
                recs.append((m["chrom"], m["pos"], m["allele_id"], m["ref"], m["alt"], tinfo, u["gt"]))
        write_truth_vcf(truth_dir / f"{pid}.vcf.gz", pid, recs, fai)
        truth_txt = "; ".join(f"{u['unit']} {u['gt']} {u['role']}" for u in tunits if u["role"] != "control") or "none"
        report.append(f"| {pid} | {ptype} | {ftype} | {base} | {info['population']} | {sex} | {plan['target_depth']}x | "
                      f"{planter} | {truth_txt} | {'; '.join(notes)} |")
        patients.append(pid)
        log("design", pid, ptype, "->", ftype, base, info["population"], sex, f"{plan['target_depth']}x", planter, truth_txt)

    (secret / "design_report.md").write_text("\n".join(report) + "\n")
    log("design", f"{len(patients)} patients designed; plans and truth in {secret}")
    return patients
