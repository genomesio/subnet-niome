"""``rd``: rare-disease short-read variant calling on real 1000 Genomes reads with planted alleles, as a task
component (from Vinh's uc04sim 0.6.0, short-read track).

build     control regions and stress windows for the round, drawn from the seed out of pinned genome-wide GIAB
          pools (pools.py, stress.py; the same generator for training and eval, seeded off-centre placement)
          -> design patients (design.py: base genome, planted
          catalogue / novel / control / stress alleles, truth) -> render (render.py: real reads of the base from its
          1000 Genomes CRAM, haplotype planter, minimap2 sr) -> QC (qc.py; failing patients are redesigned up to
          qc.max_attempts times, then dropped) -> task.json with one sample per patient, ``standard`` call mode
evaluate  per patient, genotype-exact units per stratum, solved, probe / sham false alarms, false calls at
          clean stress windows (evaluate.py); counts (patients, strata, 4)
score     recovery (allele score and solved rate) times the false-alarm factor (evaluate.composite)

Inputs pinned by sha256 (``PINS``, made by ``python3 -m niome.components.rd.prepare``): the reference bundle
(bases, natural genotypes, allele populations), the GIAB v3.3 stratifications and the minimap2 index of the
pinned reference. The catalogue and the panel template are files of this package (data/); no round coordinates
ship with it.
Remote reads (frozen releases): 1000 Genomes high-coverage CRAMs and genotype VCFs on its S3 mirror.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from ...config import MINIMAP2_VERSION, PROTOCOL_VERSION, RESOURCE_SHA256, Paths
from ...resources import reference_files, sha256_path, verify_files, verify_minimap2
from ..base import ComponentError, EvalResult, TaskComponent, read_task, write_files_json, write_task_json
from . import evaluate as E
from .common import load_catalogue, read_json, set_log, write_json

DATA = Path(__file__).parent / "data"
PINS = {
    "GRCh38.sr.mmi": "0a87924578cc9115fa1462b6912ef567741d50da46a0d172c984c1963386ad91",
    "bundle/allele_populations.json": "7c8b19d5e8704cdc1ecd7cba3af92e4a2379e034e2d57fb4785d710c1f7f02a7",
    "bundle/natural_genotypes.json": "68ef5e06486044b8bc51c76e336540571104bed91badbfde6fdcd0d74a98d035",
    "bundle/samples.json": "11730c104163ce091a3c95cb4397428899fb74c3a967a20d032c26ffbfeb74ba",
    "giab/GRCh38_SimpleRepeat_diTR_10to49_slop5.bed.gz": "bbfd5024701179790bda9fd631245eac0e3219575391e5e140d3ba23121c1618",
    "giab/GRCh38_SimpleRepeat_homopolymer_7to11_slop5.bed.gz": "68f1342dd577dcaeee6d81113f6084920a75dbccc177ec1090317b494c6b4742",
    "giab/GRCh38_SimpleRepeat_homopolymer_ge12_slop5.bed.gz": "eb6ac2f66d4d41e8e30598e5424d4de91d8345b2a912f03796cb6a7efce1c0fa",
    "giab/GRCh38_SimpleRepeat_quadTR_19to49_slop5.bed.gz": "d7db907beb6dfed75e1c9af628d6625b9e6ff404fdb28ca31300d6d120cd4f1b",
    "giab/GRCh38_SimpleRepeat_triTR_14to49_slop5.bed.gz": "b251f5056c3b1726798264b0eb901c53a16cd5e89876a8e535e32df65db433fe",
    "giab/GRCh38_nonunique_l250_m0_e0.bed.gz": "c28fbcd7e0a5351cef4dca4890ef1e7d10ce3c3992d267382fa98ece2c9889f9",
    "giab/GRCh38_notinalldifficultregions.bed.gz": "4b720f25555c4ae64dbab1578e53a64407f7e90b2ebee72eaaafce3bd9f92cbb",
    "giab/GRCh38_segdups.bed.gz": "413b505be7985d05746e6ab2a1332a3fda515b49688246ca7ace680c1744a032",
}
GENOTYPES = ("https://1000genomes.s3.amazonaws.com/1000G_2504_high_coverage/working/20201028_3202_raw_GT_with_annot/"
             "20201028_CCDG_14151_B01_GRM_WGS_2020-08-05_{chrom}.recalibrated_variants.vcf.gz")


def default_params() -> dict:
    return {
        "design": {
            "n_patients": 8,
            "type_mix": {"affected": 0.55, "carrier": 0.15, "null": 0.15, "decoy": 0.15},
            "type_counts": {},                    # optional fixed counts per type (sum = n_patients)
            "affected_recessive_mix": {"hom": 0.4, "comphet": 0.6},
            "novel_share": 0.3,
            "ancestry_mismatch_share": 0.1,
            "depth_band": [8, 30],
            "controls_per_patient": 2,
            "sham_sites_per_decoy": 3,
            "nonviable_homozygous": ["HBA_delSEA"],
            "gene_weights": {"HBB": 4, "GBA1": 5, "CYP21A2": 5, "VWF": 3, "CFH": 3},
            "clean_controls": True,
            "stress": {"patient_share": 1.0, "per_patient": 8, "hom_share": 0.25},
        },
        "controls": {                             # control regions drawn per round from GIAB easy sequence
            "n_regions": 4,
            "min_bp": 2000,
            "max_bp": 10000,
        },
        "stress": {
            "per_context": 6,                     # windows per context, drawn per round from the GIAB lists
            "window_bp": 2000,
            "min_edge_bp": 300,
            "sites": "population",                # indel windows only at real 1000 Genomes one-unit indels
        },
        "qc": {"k_min_reads": 2, "e1_min_alt_fraction_hom": 0.9, "e2_max_discordant_sites": 3,
               "e2_exclusion_bp": 300, "e3_max_relative_change": 0.1, "max_attempts": 3},
        "scoring": {"stress_weight": 0.3, "false_alarm_lambda": 1.0, "eps": 0.05},
    }


def _data_sha() -> dict:
    return {f.name: sha256_path(str(f)) for f in sorted(DATA.iterdir()) if f.is_file()}


def _render_one(args):
    cfg, regions_dir, task_dir, pid, mmi, cache, threads = args
    os.environ["NIOME_RD_THREADS"] = str(threads)
    from .render import render_patient
    return render_patient(cfg, Path(regions_dir), Path(task_dir), pid, Path(mmi), Path(cache))


class RDComponent(TaskComponent):
    name = "rd"
    version = "0.6.0+niome.2"

    def __init__(self, paths: Optional[Paths] = None):
        self.paths = paths or Paths()
        self.dir = Path(self.paths.rd_dir)
        self._catalogue = None

    def defaults(self) -> dict:
        return default_params()

    def params(self, overrides: Optional[dict] = None) -> dict:
        p = super().params(overrides)
        c = p["controls"]
        if p["design"].get("controls_per_patient", 0) > 0 and c["n_regions"] < 1:
            raise ComponentError("rd: controls.n_regions must be >= 1 when design.controls_per_patient > 0")
        if not 100 < c["min_bp"] <= c["max_bp"]:
            raise ComponentError("rd: controls need 100 < min_bp <= max_bp")
        if p["design"]["n_patients"] < 1:
            raise ComponentError("rd: design.n_patients must be >= 1")
        return p

    def fingerprint(self, params: dict) -> dict:
        return {**super().fingerprint(params), "minimap2": MINIMAP2_VERSION,
                "resources": {k: RESOURCE_SHA256[k] for k in ("reference", "reference.fai", "reference.gzi")},
                "rd": PINS, "data": _data_sha()}

    def verify_resources(self, params: dict, log=print) -> None:
        verify_files(reference_files(self.paths), log)
        files = {k: (str(self.dir / k), v) for k, v in PINS.items() if k != "GRCh38.sr.mmi"}
        verify_files(files, log, "rd resources")
        self._verify_mmi()
        verify_minimap2()

    def _verify_mmi(self):
        """The 8.6 GB index is hashed once; a stamp keyed on its size and mtime records the result."""
        mmi = self.dir / "GRCh38.sr.mmi"
        if not mmi.exists():
            raise ComponentError(f"rd: {mmi} missing (python3 -m niome.components.rd.prepare)")
        st = mmi.stat()
        stamp = self.dir / ".mmi.verified"
        key = f"{st.st_size} {st.st_mtime_ns} {PINS['GRCh38.sr.mmi']}"
        if stamp.exists() and stamp.read_text() == key:
            return
        if sha256_path(str(mmi)) != PINS["GRCh38.sr.mmi"]:
            raise ComponentError(f"rd: {mmi} does not match its pin")
        stamp.write_text(key)

    def reference(self, params: dict) -> str:
        return self.paths.reference

    # ---- build --------------------------------------------------------------------------------
    def _cfg(self, params: dict, seed: str) -> dict:
        panel = json.loads((DATA / "panel.json").read_text())
        d = dict(params["design"], planter_mix={"haplotype": 1.0}, het_vaf_bamsurgeon=[0.5, 0.06])
        return {
            "round_id": "r" + hashlib.sha256(seed.encode()).hexdigest()[:10], "tier": "subnet",
            "technology": "illumina", "design": d, "qc": params["qc"],
            "resources": {"genotype_vcf_url_template": GENOTYPES},
            "regions": {"flank": panel["flank"], "panel": panel["panel"], "homolog": panel["homolog"],
                        "control": [], "stress": []},
            "novel_regions": panel["novel_regions"],
            "_reference": self.paths.reference, "_catalogue": str(DATA / "catalogue.tsv"),
            "_cache": str(self.dir / "cache"),
        }

    def build(self, seed: str, out_dir: str, params: dict, log=print) -> None:
        import pysam
        from . import pools as P
        from . import stress as S
        from .design import design_round
        from .qc import qc_patient
        set_log(log)
        task, priv = Path(out_dir), Path(out_dir) / "private"
        (task / "public").mkdir(parents=True, exist_ok=True)
        priv.mkdir(exist_ok=True)
        cfg = self._cfg(params, seed)
        fa = pysam.FastaFile(self.paths.reference)
        st = params["stress"]
        os.makedirs(cfg["_cache"], exist_ok=True)

        # 1. control regions, then stress windows of this round (placed off-centre), all drawn from the seed and
        #    kept 1 Mb from the panel, homolog and each other's regions
        giab = self.dir / "giab"
        avoid = P.Avoid(cfg["regions"]["panel"] + cfg["regions"]["homolog"])
        if params["design"].get("controls_per_patient", 0) > 0:
            cfg["regions"]["control"] = P.pick_controls(seed, params["controls"], avoid, fa, giab)
        write_json(priv / "regions" / "controls.json", cfg["regions"]["control"])
        if params["design"].get("stress"):
            raw = S.pick(seed, st, avoid, fa, giab, GENOTYPES, Path(cfg["_cache"]))
            cfg["regions"]["stress"] = S.place(raw, seed, st)
        write_json(priv / "stress_windows.json", cfg["regions"]["stress"])

        # 2. regions
        order = {c: i for i, c in enumerate(fa.references)}
        rg = cfg["regions"]

        def bed(path, items, flank=0):
            items = sorted(items, key=lambda r: (order.get(r["chrom"], len(order)), r["start"], r["name"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(f"{r['chrom']}\t{max(0, r['start'] - 1 - flank)}\t{r['end'] + flank}\t{r['name']}\n"
                                    for r in items))
        rdir = priv / "regions"
        bed(rdir / "panel.bed", rg["panel"])
        bed(rdir / "scored.bed", rg["panel"] + rg["control"] + rg["stress"])
        bed(rdir / "extract.bed", rg["panel"] + rg["homolog"] + rg["control"] + rg["stress"], rg["flank"])
        # the caller sees the scored regions without names (names would say which window is a stress window)
        (task / "public" / "regions.bed").write_text(
            "".join("\t".join(l.split("\t")[:3]) + "\n" for l in (rdir / "scored.bed").read_text().splitlines()))

        # 3-5. design, render, QC; failing patients are redesigned
        catalogue = load_catalogue(DATA / "catalogue.tsv")
        workers = int(os.environ.get("NIOME_RD_WORKERS") or 4)
        threads = max(1, (os.cpu_count() or 4) // workers)
        todo = design_round(cfg, self.dir / "bundle", priv, seed)
        report, failed = {}, []
        for attempt in range(params["qc"]["max_attempts"] + 1):
            if attempt:
                design_round(cfg, self.dir / "bundle", priv, seed, redesign=failed)
                todo = failed
            for pid in todo:
                for f in (task / "public" / f"{pid}.bam", task / "public" / f"{pid}.bam.bai"):
                    f.unlink(missing_ok=True)
            args = [(cfg, str(rdir), str(task), pid, str(self.dir / "GRCh38.sr.mmi"), cfg["_cache"], threads)
                    for pid in todo]
            with ProcessPoolExecutor(min(workers, len(args))) as ex:
                list(ex.map(_render_one, args))
            for pid in todo:
                plan = read_json(priv / "plans" / f"{pid}.json")
                with pysam.VariantFile(str(priv / "truth" / f"{pid}.vcf.gz")) as tv:
                    tsites = {(r.chrom, r.pos, r.ref.upper(), a.upper()) for r in tv for a in (r.alts or ())}
                report[pid] = qc_patient(cfg, plan, task / "public" / f"{pid}.bam", priv / "control" / f"{pid}.bam",
                                         rdir / "scored.bed", catalogue, tsites, rg["stress"], fa)
            failed = sorted(p for p, r in report.items() if not r["pass"])
            if not failed:
                break
        for pid in failed:                         # still failing after max_attempts: not part of the task
            for f in (task / "public" / f"{pid}.bam", task / "public" / f"{pid}.bam.bai"):
                f.unlink(missing_ok=True)
        pids = sorted(p for p in report if p not in failed)
        if not pids:
            raise ComponentError("rd: every patient failed QC")
        shutil.rmtree(priv / "control", ignore_errors=True)
        write_json(priv / "qc.json", report)
        meta = {}
        for pid in pids:
            plan = read_json(priv / "plans" / f"{pid}.json")
            r = report[pid]
            meta[pid] = {"sex": plan["sex"], "unscorable": sorted(r["unscorable"]),
                         "excluded_probes": r["excluded_probes"], "clean_stress": r["clean_stress"]}
        write_json(priv / "eval.json", {"patients": meta, "dropped": failed})
        write_task_json(out_dir, self, params, PROTOCOL_VERSION, "standard",
                        [{"id": pid, "bam": f"public/{pid}.bam", "regions": "public/regions.bed",
                          "sex": meta[pid]["sex"]} for pid in pids],
                        task_id=hashlib.sha256((seed + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16],
                        n_patients=len(pids), dropped=len(failed), n_stress_windows=len(rg["stress"]),
                        fingerprint=self.fingerprint(params))
        write_files_json(out_dir)
        log(f"[rd] {len(pids)} patients ({len(failed)} dropped by QC), {len(rg['stress'])} stress windows -> {out_dir}",
            flush=True)

    # ---- evaluate -----------------------------------------------------------------------------
    def catalogue(self) -> dict:
        if self._catalogue is None:
            self._catalogue = {a["allele_id"]: a for a in load_catalogue(DATA / "catalogue.tsv")}
        return self._catalogue

    def evaluate(self, task_dir: str, calls: dict[str, Optional[str]], params: dict) -> EvalResult:
        import pysam
        priv = Path(task_dir) / "private"
        meta = read_json(priv / "eval.json")["patients"]
        pids = [s["id"] for s in read_task(task_dir)["samples"]]
        fa = pysam.FastaFile(self.paths.reference)
        counts = np.zeros((len(pids), len(E.STRATA), len(E.COLS)), np.int64)
        parsed, detail, n_calls, valid, error = {}, {}, 0, True, ""
        for i, pid in enumerate(pids):
            try:
                parsed[pid] = E.calls_of(calls.get(pid), fa)
            except E.BadVCF as e:
                valid, error = False, f"{pid}: {e}"
                break
        if not valid:
            parsed = {}
        for i, pid in enumerate(pids):
            plan = read_json(priv / "plans" / f"{pid}.json")
            truth = E.load_truth(priv / "truth" / f"{pid}.vcf.gz", fa, set(meta[pid]["unscorable"]))
            c = parsed.get(pid, {})
            n_calls += len(c)
            counts[i], detail[pid] = E.patient_counts(plan, truth, meta[pid], c, fa, self.catalogue())
        if not valid:
            counts[:] = 0
        return EvalResult(counts, valid, error, E.output_hash(parsed) if valid else "", n_calls, {"patients": detail})

    def score(self, totals: np.ndarray, params: dict) -> tuple[float, dict]:
        return E.composite(totals, params["scoring"])

    def score_batch(self, totals: np.ndarray, params: dict) -> np.ndarray:
        return E.composite_batch(totals, params["scoring"])

    def summary(self, totals: np.ndarray, params: dict) -> dict:
        return E.summary(totals)

    def perfect_calls(self, task_dir: str) -> dict[str, str]:
        """Per sample, a call set equal to the truth (conformance)."""
        return {s["id"]: os.path.join(task_dir, "private", "truth", f"{s['id']}.vcf.gz")
                for s in read_task(task_dir)["samples"]}
