"""Offline tests of the rd component (no network, no GRCh38): Vinh's uc04sim pipeline/tests (short-read track)
ported to the component, plus stress placement and the per-patient counts / score."""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pysam
import pytest

from niome.components.rd import common, design, evaluate as E, pools, render, stress

TOY_CATALOGUE = """allele_id\tgene\tchrom\tpos\tref\talt\tname\tclinvar\tinheritance\tancestry\thaplotype\tend
AR_SNV1\tGENEA\tchr11\t5000\t{a5000}\t{b5000}\ttoy recessive SNV\t\tAR\tAFR\t\t
AR_SNV2\tGENEA\tchr11\t5600\t{a5600}\t{b5600}\ttoy recessive SNV 2\t\tAR\tEAS\t\t
AR_DEL\tGENEA\tchr11\t6000\t{d6000}\t{a6000}\ttoy recessive deletion\t\tAR\tEUR\t\t
XL_SNV\tGENEX\tchrX\t4000\t{x4000}\t{y4000}\ttoy X-linked SNV\t\tXL\tAFR\t\t
XL_H1\tGENEX\tchrX\t4500\t{x4500}\t{y4500}\ttoy X haplotype member 1\t\tXL\tAFR\tXL_HAP\t
XL_H2\tGENEX\tchrX\t4900\t{x4900}\t{y4900}\ttoy X haplotype member 2\t\tXL\tAFR\tXL_HAP\t
AD_SNV\tGENED\tchr11\t12000\t{a12000}\t{b12000}\ttoy dominant SNV\t\tAD\tEUR\t\t
AR_SV\tGENEA\tchr11\t7999\t{a7999}\t<DEL>\ttoy recessive 1.5 kb deletion\t\tAR\tAFR,EAS,EUR\t\t9500
"""
POPS = [("YRI", "AFR"), ("KHV", "EAS"), ("GBR", "EUR")]


def other(b):
    return {"A": "G", "C": "T", "G": "A", "T": "C"}[b]


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    d = tmp_path_factory.mktemp("toy")
    rnd = random.Random(1)
    seqs = {c: "".join(rnd.choice("ACGT") for _ in range(20000)) for c in ("chr11", "chrX", "chr6")}
    fa = d / "toy.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in seqs.items()))
    pysam.faidx(str(fa))
    b = lambda c, p: seqs[c][p - 1]  # noqa: E731
    cat = TOY_CATALOGUE.format(
        a5000=b("chr11", 5000), b5000=other(b("chr11", 5000)), a5600=b("chr11", 5600), b5600=other(b("chr11", 5600)),
        d6000=seqs["chr11"][5999:6002], a6000=b("chr11", 6000), x4000=b("chrX", 4000), y4000=other(b("chrX", 4000)),
        x4500=b("chrX", 4500), y4500=other(b("chrX", 4500)), x4900=b("chrX", 4900), y4900=other(b("chrX", 4900)),
        a12000=b("chr11", 12000), b12000=other(b("chr11", 12000)), a7999=b("chr11", 7999))
    ref = d / "bundle"
    ref.mkdir()
    (d / "catalogue.tsv").write_text(cat)
    samples, nat = {}, {}
    for i in range(150):
        pop, sup = POPS[i % 3]
        s = f"S{i:03d}"
        samples[s] = {"sample": s, "run": f"R{i}", "population": pop, "superpopulation": sup,
                      "sex": "male" if i % 2 else "female", "reads_url": f"file://{s}.cram"}
        nat[s] = {}
    nat["S000"] = {"AR_SNV1": "0/1"}
    nat["S003"] = {"AR_SNV1": "1/1"}
    pops = {"AR_SNV1": {"YRI": 2}, "XL_SNV": {"YRI": 5}, "XL_H1": {"YRI": 3}, "XL_H2": {"YRI": 3}}
    (ref / "samples.json").write_text(json.dumps(samples))
    (ref / "natural_genotypes.json").write_text(json.dumps(nat))
    (ref / "allele_populations.json").write_text(json.dumps(pops))
    return {"dir": d, "fa": fa, "ref": ref, "seqs": seqs}


@pytest.fixture(autouse=True)
def no_remote_base_variants(monkeypatch):
    """The toy bases have no variant calls; design must not reach the network."""
    monkeypatch.setattr(design, "base_variant_near", lambda *a, **k: False)


def toy_cfg(toy, **design_overrides):
    d = {"n_patients": 40, "type_mix": {"affected": 0.55, "carrier": 0.15, "null": 0.15, "decoy": 0.15},
         "affected_recessive_mix": {"hom": 0.4, "comphet": 0.6}, "novel_share": 0.3, "ancestry_mismatch_share": 0.1,
         "depth_band": [8, 20], "planter_mix": {"haplotype": 1.0}, "het_vaf_bamsurgeon": [0.5, 0.06],
         "controls_per_patient": 2, "sham_sites_per_decoy": 2}
    d.update(design_overrides)
    return {"round_id": "toy-0001", "tier": "T2", "technology": "illumina",
            "resources": {"genotype_vcf_url_template": "file://none/{chrom}.vcf.gz"},
            "regions": {"flank": 100, "panel": [{"name": "TOY_A", "chrom": "chr11", "start": 3001, "end": 14000, "genes": "GENEA,GENED"},
                                                {"name": "TOY_X", "chrom": "chrX", "start": 3001, "end": 6000, "genes": "GENEX"}],
                        "homolog": [], "control": [{"name": "CTRL", "chrom": "chr6", "start": 2000, "end": 9000}], "stress": []},
            "novel_regions": [{"gene": "GENEA", "chrom": "chr11", "start": 5100, "end": 5500, "inheritance": "AR", "note": "toy exon"}],
            "design": d, "qc": {}, "_reference": str(toy["fa"]), "_catalogue": str(toy["dir"] / "catalogue.tsv"),
            "_cache": str(toy["dir"])}


def run_design(toy, out: Path, seed="toy-seed", **kw):
    common.set_log(lambda *a, **k: None)
    return design.design_round(toy_cfg(toy, **kw), toy["ref"], out, seed)


def digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def plans(out: Path):
    return [json.loads(p.read_text()) for p in sorted((out / "plans").glob("*.json"))]


def truth(out: Path, pid: str):
    with gzip.open(out / "truth" / f"{pid}.vcf.gz", "rt") as fh:
        return [l.rstrip("\n").split("\t") for l in fh if not l.startswith("#")]


# ----------------------------------------------------------------------------- design
def test_design_is_deterministic(toy, tmp_path):
    run_design(toy, tmp_path / "a")
    run_design(toy, tmp_path / "b")
    assert digest(tmp_path / "a") == digest(tmp_path / "b")


def test_other_seed_gives_other_round(toy, tmp_path):
    run_design(toy, tmp_path / "a")
    run_design(toy, tmp_path / "b", seed="another-seed")
    assert digest(tmp_path / "a" / "plans") != digest(tmp_path / "b" / "plans")


def test_plausibility_rules(toy, tmp_path):
    out = tmp_path / "r"
    run_design(toy, out)
    ps = plans(out)
    assert len({p["base_sample"] for p in ps}) == len(ps), "a base sample was used twice"
    nat = json.loads((toy["ref"] / "natural_genotypes.json").read_text())
    kinds = set()
    for p in ps:
        kinds.add(p["kind"])
        assert p["planter"] == "haplotype"
        causal = [x for x in p["planted"] if x["role"] == "causal"]
        for x in causal:
            for v in x["variants"]:
                assert v["allele_id"] not in nat[p["base_sample"]], "planted an allele the base already carries"
        for rec in truth(out, p["patient"]):
            if rec[9] == "1":
                assert p["sex"] == "male", "hemizygous genotype in a female (P-b)"
        if p["kind"] == "hemi":
            assert p["sex"] == "male"
        if p["kind"] == "comphet":
            assert sorted(tuple(x["haps"]) for x in causal) == [(0,), (1,)], "compound het not in trans (P-a)"
        if p["design_type"] == "decoy":
            assert p["sham_sites"], "decoy patient without sham sites"
        planted_sites = {(v["chrom"], v["pos"]) for x in p["planted"] for v in x["variants"]}
        assert not planted_sites & {(q["chrom"], q["pos"]) for q in p["probes"]}, "probe on a planted site"
    assert {"hom", "comphet", "hemi", "het", "none"} <= kinds


def test_natural_allele_completes_genotype(toy, tmp_path):
    out = tmp_path / "r"
    run_design(toy, out)
    for p in plans(out):
        if p["base_sample"] in ("S000", "S003"):
            assert any(r[2] == "AR_SNV1" for r in truth(out, p["patient"]))


def test_truth_and_plan_agree(toy, tmp_path):
    out = tmp_path / "r"
    run_design(toy, out)
    for p in plans(out):
        t = {r[2]: r for r in truth(out, p["patient"])}
        for x in p["planted"]:
            for v in x["variants"]:
                assert v["allele_id"] in t
                assert t[v["allele_id"]][3] == v["ref"] and t[v["allele_id"]][4] == v["alt"]
                assert toy["seqs"][v["chrom"]][v["pos"] - 1:v["pos"] - 1 + len(v["ref"])] == v["ref"]


def test_renderer_never_writes_truth():
    src = Path(render.__file__).read_text()
    assert '"truth"' not in src and "write_truth_vcf" not in src


def test_no_structural_alleles_on_short_reads(toy, tmp_path):
    run_design(toy, tmp_path / "sr")
    assert not any(v["alt"] == "<DEL>" for p in plans(tmp_path / "sr") for x in p["planted"] for v in x["variants"])


def test_redesign_changes_only_named_patients(toy, tmp_path):
    out = tmp_path / "r"
    run_design(toy, out)
    before = {p.name: p.read_bytes() for p in (out / "plans").glob("*.json")}
    tbefore = {p.name: p.read_bytes() for p in (out / "truth").glob("*.vcf.gz")}
    design.design_round(toy_cfg(toy), toy["ref"], out, "toy-seed", ["P002"])
    after = {p.name: p.read_bytes() for p in (out / "plans").glob("*.json")}
    assert sorted(k for k in before if before[k] != after[k]) == ["P002.json"]
    assert all(tbefore[p.name] == p.read_bytes() for p in (out / "truth").glob("*.vcf.gz") if p.name != "P002.vcf.gz")
    bases = [json.loads(v)["base_sample"] for v in after.values()]
    assert len(bases) == len(set(bases))


def test_x_linked_dominant_heterozygous_female_is_affected():
    u = [{"role": "causal", "gene": "IKBKG", "inheritance": "XLD", "gt": "0/1"}]
    assert design.final_type(u, "female") == "affected"
    assert design.final_type([dict(u[0], inheritance="XL")], "female") == "carrier"


# ----------------------------------------------------------------------------- planting
def make_read(seq, start, cigar, name="r1"):
    hdr = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr11", "LN": 20000}]})
    r = pysam.AlignedSegment(hdr)
    r.query_name, r.query_sequence, r.reference_id, r.reference_start = name, seq, 0, start
    r.cigarstring, r.query_qualities, r.flag = cigar, pysam.qualitystring_to_array("I" * len(seq)), 0
    return r


def test_edit_read_snv_del_ins(toy):
    fa = pysam.FastaFile(str(toy["fa"]))
    s = toy["seqs"]["chr11"]
    r = make_read(s[999:1149], 999, "150M")
    snv = {"pos": 1050, "ref": s[1049], "alt": other(s[1049]), "allele_id": "x"}
    seq, _ = render.edit_read(r, snv, fa)
    assert seq[50] == snv["alt"] and len(seq) == 150
    dl = {"pos": 1060, "ref": s[1059:1062], "alt": s[1059], "allele_id": "d"}
    seq, _ = render.edit_read(r, dl, fa)
    assert seq == s[999:1060] + s[1062:1151] and len(seq) == 150
    ins = {"pos": 1070, "ref": s[1069], "alt": s[1069] + "AC", "allele_id": "i"}
    seq, _ = render.edit_read(r, ins, fa)
    assert seq == (s[999:1070] + "AC" + s[1070:1149])[:150]


def test_read_backed_phasing():
    snps = [("chr11", 100, "A", "G"), ("chr11", 300, "C", "T"), ("chr11", 900, "G", "A"), ("chr11", 5000, "T", "C")]
    votes = {}
    for i in range(10):
        votes[f"a{i}"] = {0: 1, 1: 0}
        votes[f"b{i}"] = {1: 0, 2: 1}
        votes[f"c{i}"] = {0: 0, 1: 1}
    block, phase = render.phase_blocks(snps, votes)
    assert block[0] == block[1] == block[2] != block[3]
    assert phase[0] != phase[1] and phase[2] == phase[0]
    assert render.pair_haplotype({0: 1}, block, phase, block[0]) == render.pair_haplotype({2: 1}, block, phase, block[0])
    assert render.pair_haplotype({3: 1}, block, phase, block[0]) is None


# ----------------------------------------------------------------------------- stress
def test_population_indels_lookup():
    class Rec:
        def __init__(self, pos, ref, alts, af, ok=True):
            self.pos, self.ref, self.alts = pos, ref, alts
            self.info = {"AF": af}
            self.filter = {"PASS": 1} if ok else {}

    class VF:
        def fetch(self, c, a, b):
            return [Rec(99, "CA", ("C",), (0.2,)), Rec(99, "C", ("CA", "CAA"), (0.1, 0.3)),
                    Rec(99, "C", ("CA",), (0.5,), ok=False), Rec(98, "G", ("GA",), (0.4,))]
    pi = stress.PopulationIndels.__new__(stress.PopulationIndels)
    pi.vf, pi.memo = {"chr1": VF()}, {}
    assert pi.at("chr1", 100, "A") == {1: 0.1, -1: 0.2}


def test_linked_variants_join_the_stress_unit():
    w = {"linked": [{"pos": 130, "ref": "G", "alt": "T"}, {"pos": 150, "ref": "AC", "alt": "A"}]}
    row = {"allele_id": "STRESS_P001_3", "chrom": "chr1", "pos": 100, "ref": "CA", "alt": "C",
           "name": "stress homopolymer -1 unit (A)", "gene": "STRESS_homopolymer_001", "context": "homopolymer",
           "tract": [101, 110]}
    rows = stress.linked_rows(w, row)
    assert [x["allele_id"] for x in rows] == ["STRESS_P001_3_L1", "STRESS_P001_3_L2"]
    assert rows[1]["pos"] == 150 and rows[1]["ref"] == "AC" and rows[1]["gene"] == row["gene"]
    assert stress.linked_rows({}, row) == []


def test_stress_repeat_unit_and_variants(tmp_path):
    assert stress._repeat_unit("AAAAAAAA") == "A"
    assert stress._repeat_unit("ACACACACA") == "AC"
    assert stress._repeat_unit("TTTGTTTGTTTG") == "TTTG"
    assert stress._repeat_unit("ACGTTGCA") is None
    fa = tmp_path / "s.fa"
    fa.write_text(">chr1\n" + "GCTAGC" * 10 + "C" + "A" * 12 + "G" + "GCTAGC" * 10 + "\n")
    pysam.faidx(str(fa))
    f = pysam.FastaFile(str(fa))
    w = {"name": "STRESS_homopolymer_01", "context": "homopolymer", "chrom": "chr1", "feature_start": 62,
         "feature_end": 73, "unit": "A"}
    seen = set()
    for i in range(20):
        v = stress.stress_variant(random.Random(i), f, w, set(), str(i))
        assert v["pos"] == 61 and v["ref"][0] == "C" and v["tract"] == [62, 73]
        seen.add((v["ref"], v["alt"]))
    assert seen == {("CA", "C"), ("C", "CA")}


def test_stress_sites_in_design(toy, tmp_path, monkeypatch):
    windows = [
        {"name": "STRESS_segdup_01", "context": "segdup", "chrom": "chr6", "start": 10000, "end": 12200,
         "feature_start": 11000, "feature_end": 11200, "unit": ""},
        {"name": "STRESS_segdup_02", "context": "segdup", "chrom": "chr6", "start": 14000, "end": 16200,
         "feature_start": 15000, "feature_end": 15200, "unit": ""},
        {"name": "STRESS_low_mappability_01", "context": "low_mappability", "chrom": "chr6", "start": 17000,
         "end": 19200, "feature_start": 18000, "feature_end": 18200, "unit": ""},
    ]
    monkeypatch.setattr(design, "base_variant_near", lambda tmpl, cache, s, c, a, b, pad=20: a == 15000)
    cfg = toy_cfg(toy, stress={"patient_share": 1.0, "per_patient": 2, "hom_share": 0.25})
    cfg["regions"]["stress"] = windows
    out = tmp_path / "s"
    design.design_round(cfg, toy["ref"], out, "toy-seed")
    for p in plans(out):
        st = [x for x in p["planted"] if x["role"] == "stress"]
        assert sorted(x["stratum"] for x in st) == ["stress_low_mappability", "stress_segdup"]
        for x in st:
            assert not 15000 <= x["variants"][0]["pos"] <= 15200
        recs = [r for r in truth(out, p["patient"]) if r[2].startswith("STRESS_")]
        assert len(recs) == 2 and all("ROLE=stress" in r[7] for r in recs)


def test_stress_windows_are_placed_off_centre_by_seed():
    st = {"window_bp": 2000, "min_edge_bp": 300}
    ws = [{"name": f"w{i}", "chrom": "chr1", "feature_start": 100_000 + 50_000 * i, "feature_end": 100_011 + 50_000 * i}
          for i in range(40)]
    a, b = stress.place(ws, "seed-a", st), stress.place(ws, "seed-b", st)
    assert a == stress.place(ws, "seed-a", st)
    offsets = [w["feature_start"] - w["start"] for w in a]
    assert all(300 <= o <= 2000 - 300 - 12 for o in offsets)
    assert len(set(offsets)) > 30                                      # not a fixed offset
    assert offsets != [w["feature_start"] - w["start"] for w in b]     # changes with the round seed
    assert all(w["end"] - w["start"] + 1 == 2000 for w in a)


def test_no_shipped_data_file_holds_round_coordinates():
    """Templates only: the package data are the panel template and the catalogue; every round coordinate (stress
    windows, control regions) comes from the seed."""
    data = Path(stress.__file__).parent / "data"
    assert sorted(p.name for p in data.iterdir() if p.is_file()) == ["catalogue.tsv", "panel.json"]
    panel = json.loads((data / "panel.json").read_text())
    assert "control" not in panel and not hasattr(stress, "train_windows")
    from niome.components import get
    p = get("rd").defaults()
    assert "split" not in p["stress"] and "train_exclusion_bp" not in p["stress"]


# ----------------------------------------------------------------------------- pools and picks
def write_bed_gz(path, rows):
    with gzip.open(path, "wt") as fh:
        fh.write("".join(f"{c}\t{s}\t{e}\n" for c, s, e in rows))


@pytest.fixture
def genome(tmp_path):
    """A random 3-chromosome genome with an N block, and GIAB-like BEDs in a giab/ directory."""
    rnd = random.Random(7)
    seqs = {c: "".join(rnd.choice("ACGT") for _ in range(400_000)) for c in ("chr1", "chr2", "chr3")}
    seqs["chr3"] = seqs["chr3"][:100_000] + "N" * 5000 + seqs["chr3"][105_000:]
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in seqs.items()))
    pysam.faidx(str(fa))
    giab = tmp_path / "giab"
    giab.mkdir()
    easy = [(c, s, s + 6000) for c in ("chr1", "chr2", "chr3") for s in range(0, 390_000, 10_000)]
    easy += [("chrX", 0, 50_000), ("chr1", 395_000, 396_000)]      # not autosomal / too short
    write_bed_gz(giab / "GRCh38_notinalldifficultregions.bed.gz", easy)
    pools._EASY_CACHE.clear()
    return {"fa": pysam.FastaFile(str(fa)), "giab": giab, "seqs": seqs}


CP = {"n_regions": 3, "min_bp": 2000, "max_bp": 4000}   # 1 Mb buffers: one region per toy chromosome


def test_avoid_uses_full_interval_overlap():
    av = pools.Avoid([{"chrom": "chr1", "start": 2_000_001, "end": 2_001_000}])   # buffer: 1_000_001..3_001_000
    assert av.hits("chr1", 900_000, 1_000_001)          # starts before the buffer, ends inside it (old test missed it)
    assert av.hits("chr1", 0, 5_000_000)                # spans the whole buffer
    assert not av.hits("chr1", 900_000, 1_000_000)      # ends one base before
    assert not av.hits("chr1", 3_001_000, 3_002_000)    # starts one base after
    assert not av.hits("chr2", 2_000_000, 2_000_100)


def test_interval_index_overlaps():
    ix = pools.IntervalIndex([("chr1", 100, 200), ("chr1", 150, 1000), ("chr1", 2000, 2010)])
    assert ix.overlaps("chr1", 950, 960) and ix.overlaps("chr1", 199, 200) and ix.overlaps("chr1", 2009, 3000)
    assert not ix.overlaps("chr1", 1000, 2000) and not ix.overlaps("chr1", 0, 100) and not ix.overlaps("chr2", 0, 9)


def test_pick_controls_is_seeded_and_in_easy_sequence(genome):
    a = pools.pick_controls("seed-a", CP, pools.Avoid(), genome["fa"], genome["giab"])
    assert a == pools.pick_controls("seed-a", CP, pools.Avoid(), genome["fa"], genome["giab"])
    b = pools.pick_controls("seed-b", CP, pools.Avoid(), genome["fa"], genome["giab"])
    assert a != b
    assert [x["name"] for x in a] == ["CTRL_01", "CTRL_02", "CTRL_03"]
    for x in a + b:
        assert x["chrom"] in ("chr1", "chr2", "chr3")
        assert 2000 <= x["end"] - x["start"] + 1 <= 4000
        s0 = (x["start"] - 1) // 10_000 * 10_000
        assert s0 < x["start"] and x["end"] <= s0 + 6000, "a control left its easy interval"
        assert "N" not in genome["seqs"][x["chrom"]][x["start"] - 1:x["end"]]


def test_pick_controls_respects_buffers_and_spacing(genome):
    panel = [{"chrom": "chr1", "start": 1, "end": 400_000}]
    av = pools.Avoid(panel, bp=0)
    got = pools.pick_controls("s", dict(CP, n_regions=2), av, genome["fa"], genome["giab"])
    assert all(x["chrom"] != "chr1" for x in got)
    # each pick is buffered against the next (1 Mb > every toy chromosome): one per chromosome at most
    assert len({x["chrom"] for x in got}) == 2
    with pytest.raises(ValueError):
        pools.pick_controls("s", dict(CP, n_regions=3), pools.Avoid(panel, bp=0), genome["fa"], genome["giab"])


def test_stress_pick_full_overlap_and_one_context_per_tract(genome, monkeypatch):
    giab = genome["giab"]
    seg = [("chr2", s, s + 5000) for s in range(0, 380_000, 20_000)]
    # short low-mappability pieces over the first 3 kb of every segdup (too short to be picked themselves) and
    # pickable ones on chr3
    lowmap = sorted([("chr2", s + k * 300, s + k * 300 + 300) for s in range(0, 380_000, 20_000) for k in range(10)] +
                    [("chr3", s, s + 3000) for s in range(150_000, 380_000, 25_000)])
    write_bed_gz(giab / "GRCh38_segdups.bed.gz", seg)
    write_bed_gz(giab / "GRCh38_nonunique_l250_m0_e0.bed.gz", lowmap)
    for f in stress.CONTEXT_FILES["homopolymer"] + stress.CONTEXT_FILES["str"]:
        write_bed_gz(giab / Path(f).name, [])
    stress._BED_CACHE.clear()
    stress._INDEX_CACHE.clear()
    # a buffer over chr1 and over chr3 up to 160_000: the chr3 interval at 150_000-153_000 starts before the buffer
    # ends; only the full overlap test drops it
    av = pools.Avoid([{"chrom": "chr1", "start": 1, "end": 400_000},
                      {"chrom": "chr3", "start": 1, "end": 160_000}], bp=0)
    st = {"per_context": 50, "sites": "reference"}
    ws = stress.pick("s", st, av, genome["fa"], giab, "", Path("."))
    lm = [w for w in ws if w["context"] == "low_mappability"]
    sd = [w for w in ws if w["context"] == "segdup"]
    assert lm and sd
    for w in ws:
        assert w["chrom"] != "chr1" and not (w["chrom"] == "chr3" and w["feature_start"] <= 160_000)
    # low_mappability comes first in CONTEXTS: a segdup window never lies in a low-mappability interval
    for w in sd:
        assert not any(c == w["chrom"] and w["feature_start"] <= e and w["feature_end"] > s for c, s, e in lowmap)
    assert ws == stress.pick("s", st, av, genome["fa"], giab, "", Path("."))


def test_linked_variants_only_in_cis(monkeypatch):
    """Unphased calls: a het variant next to a het indel may be in trans; it is copied only when the carrier is
    homozygous for the indel or for the variant."""
    recs = [(99, "CA", ("C",), ["PASS"], {"HET": (0, 1), "HOM": (1, 1)}),        # the -1 indel at fs - 1 = 99
            (120, "G", ("T",), ["PASS"], {"HET": (0, 1), "HOM": (0, 1)}),        # het in both carriers
            (130, "A", ("G",), ["PASS"], {"HET": (1, 1), "HOM": (0, 0)})]        # hom in HET
    pi = stress.PopulationIndels.__new__(stress.PopulationIndels)

    class VF:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def fetch(self, *a):
            class R:
                def __init__(self, x):
                    self.pos, self.ref, self.alts = x[0], x[1], x[2]
                    self.filter = {k: 1 for k in x[3]}
                    self.samples = {n: {"GT": g} for n, g in x[4].items()}
            return [R(x) for x in recs]
    pi._open = lambda chrom, drop: VF()

    class Pick:
        def __init__(self, who):
            self.who = who

        def randrange(self, n):
            return ["HET", "HOM"].index(self.who)
    het = pi.linked("chr1", 100, 110, "A", -1, Pick("HET"))
    hom = pi.linked("chr1", 100, 110, "A", -1, Pick("HOM"))
    assert [x["pos"] for x in het] == [130]          # the het-het neighbour at 120 is dropped
    assert [x["pos"] for x in hom] == [120]          # a homozygous indel carrier: all its variants are in cis


def test_control_variant_skips_base_variants(toy, monkeypatch):
    cfg = toy_cfg(toy)
    fa = pysam.FastaFile(str(toy["fa"]))
    seen = []

    def near(tmpl, cache, s, c, a, b, pad=20):
        seen.append((s, a, pad))
        return a % 2 == 0                         # the base varies at every even position
    monkeypatch.setattr(design, "base_variant_near", near)
    for i in range(30):
        v = design.control_variant(cfg, random.Random(i), fa, set(), str(i), "S001")
        assert v["pos"] % 2 == 1 and v["chrom"] == "chr6"
    assert all(s == "S001" and pad == 20 for s, _, pad in seen)


# ----------------------------------------------------------------------------- scoring
def test_genotype_exact_scoring():
    het, hom, hap = {"dose": 1, "ploidy": 2}, {"dose": 2, "ploidy": 2}, {"dose": 1, "ploidy": 1}
    assert E.gt_ok("0/1", het) and not E.gt_ok("0/1", hom)
    assert E.gt_ok("1/1", hom) and not E.gt_ok("1/1", het)
    assert E.gt_ok("1", hap) and E.gt_ok("1", hom) and not E.gt_ok("1", het)
    assert not E.gt_ok("0/1", None)


class FakeFa:
    def __init__(self, seq):
        self.seq = seq

    def fetch(self, chrom, a, b):
        return self.seq[a:b]


def write_vcf(path, rows):
    lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS"]
    lines += [f"chr1\t{p}\t.\t{r}\t{a}\t30\t{f}\t.\tGT\t{g}" for p, r, a, g, f in rows]
    Path(path).write_text("\n".join(lines) + "\n")
    return str(path)


def test_patient_counts_and_false_calls(tmp_path):
    seq = "ACGT" * 2500
    fa = FakeFa(seq)
    truth = {("chr1", 100, seq[99], "T" if seq[99] != "T" else "G"): {"unit": "U1", "role": "causal", "stratum": "known", "gt": "0/1"},
             ("chr1", 500, seq[499], "T" if seq[499] != "T" else "G"): {"unit": "S1", "role": "stress", "stratum": "stress_segdup", "gt": "0/1"}}
    plan = {"final_type": "affected", "probes": [{"chrom": "chr1", "pos": 900, "allele_id": "PR1"}], "sham_sites": []}
    meta = {"excluded_probes": [], "clean_stress": [{"name": "W", "context": "segdup", "chrom": "chr1", "start": 2000, "end": 2100}]}
    k1, k2 = list(truth)
    good = E.read_vcf(write_vcf(tmp_path / "a.vcf", [(k1[1], k1[2], k1[3], "0/1", "PASS"), (k2[1], k2[2], k2[3], "0/1", "PASS")]), fa, True)
    c, d = E.patient_counts(plan, truth, meta, good, fa, {})
    assert d["solved"] and c[E.IDX["known_snv"]].tolist()[:2] == [1, 1] and c[E.IDX["stress_segdup"], 3] == 0
    # a call in the clean stress window and a filtered call: the first counts against segdup, the second is ignored
    noisy = E.read_vcf(write_vcf(tmp_path / "b.vcf", [(k1[1], k1[2], k1[3], "0/1", "PASS"), (k2[1], k2[2], k2[3], "1/1", "PASS"),
                                                      (2050, seq[2049], "T" if seq[2049] != "T" else "G", "0/1", "PASS"),
                                                      (2060, seq[2059], "T" if seq[2059] != "T" else "G", "0/1", "LowQual")]), fa, True)
    c2, d2 = E.patient_counts(plan, truth, meta, noisy, fa, {})
    assert d2["solved"] and d2["stress_false_calls"] == ["W"]
    assert c2[E.IDX["stress_segdup"]].tolist() == [0, 1, 0, 1]
    # wrong genotype at the causal site: not solved
    bad = E.read_vcf(write_vcf(tmp_path / "c.vcf", [(k1[1], k1[2], k1[3], "1/1", "PASS")]), fa, True)
    c3, d3 = E.patient_counts(plan, truth, meta, bad, fa, {})
    assert not d3["solved"] and c3[E.IDX["patient"]].tolist() == [0, 1, 0, 0]


def test_composite_matches_batch_and_bounds():
    sc = {"stress_weight": 0.3, "false_alarm_lambda": 1.0, "eps": 0.05}
    rng = np.random.default_rng(0)
    for _ in range(200):
        t = np.zeros((len(E.STRATA), 4), np.int64)
        for s in E.DISEASE + E.STRESS:
            if rng.random() < 0.6:
                n = int(rng.integers(1, 10))
                t[E.IDX[s], :2] = (rng.integers(0, n + 1), n)
                if s in E.STRESS:
                    t[E.IDX[s], 3] = rng.integers(0, 3)
        n = int(rng.integers(1, 10))
        t[E.IDX["patient"]] = (0, n, rng.integers(0, n + 1), rng.integers(0, 4))
        s, _ = E.composite(t, sc)
        assert 0 <= s <= 1 and abs(s - E.composite_batch(t[None], sc)[0]) < 1e-12
    perfect = np.zeros((len(E.STRATA), 4), np.int64)
    perfect[E.IDX["known_snv"], :2] = (5, 5)
    perfect[E.IDX["stress_str"], :2] = (3, 3)
    perfect[E.IDX["patient"]] = (0, 4, 4, 0)
    assert E.composite(perfect, sc)[0] == pytest.approx(1.0)
    worse = perfect.copy()
    worse[E.IDX["stress_str"], 3] = 2                  # false calls at clean stress windows lower the score
    assert E.composite(worse, sc)[0] < 1.0


def test_params_merge_recursively_and_refuse_unknown_keys():
    from niome.components import ComponentError, get
    c = get("rd")
    p = c.params({"design": {"stress": {"per_patient": 4}, "type_counts": {"affected": 8}}})
    assert p["design"]["stress"] == {"patient_share": 1.0, "per_patient": 4, "hom_share": 0.25}
    assert p["design"]["type_counts"] == {"affected": 8}           # empty-default maps are replaced
    with pytest.raises(ComponentError):
        c.params({"design": {"stress": {"no_such": 1}}})


def test_population_indels_reopen_after_cut_off_stream(monkeypatch):
    import threading
    import time
    from niome.components.rd import stress
    monkeypatch.setattr(time, "sleep", lambda s: None)       # retry() backs off with time.sleep

    class Rec:
        pos, ref, alts, info = 99, "A", ("AT",), {"AF": (0.2,)}
        filter = {"PASS": 1}

    opened = []

    class VF:
        def __init__(self, broken):
            self.broken = broken

        def fetch(self, *a):
            if self.broken:
                raise OSError("truncated file")
            return iter([Rec()])

        def close(self):
            raise ConnectionAbortedError("closing failed")

    pi = stress.PopulationIndels.__new__(stress.PopulationIndels)
    pi.vf, pi.memo = {}, {}
    pi._local = threading.local()
    pi._open = lambda chrom, drop: opened.append(chrom) or VF(len(opened) == 1)
    assert pi.at("chr1", 100, "T") == {1: 0.2, -1: 0.0}
    assert len(opened) == 2
