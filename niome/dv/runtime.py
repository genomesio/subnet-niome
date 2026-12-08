"""Run the pinned DeepVariant image: shared candidate generation per task, one call per model.

Two backends execute the same commands inside google/deepvariant:1.10.0:
  docker   docker run --rm --network none -v <exchange>:/svs <image@digest> ...
  chroot   chroot <rootfs> ... (an unpacked copy of the image; scripts/deepvariant/pull_image.py)

All files move through one exchange directory (host path <-> /svs inside the image). The miner's
weights never become code: dvtools.py npz2ckpt rebuilds DeepVariant's own InceptionV3 from the
trusted image and only assigns the tensors.

Two call modes, chosen by the task (task.json ``call_mode``), run per sample of the task:

  anchored   make_examples on the task's candidates (vcf_candidate_importer, once per sample) -> keep
             SV-sized sites -> per model: call_variants -> cvo2vcf (the model's argmax genotype)    [sv]
  standard   make_examples with DeepVariant's own candidate discovery (WGS calling flags from the model's
             example_info.json, small model off so every candidate reaches the miner's weights; haploid
             chrX/chrY outside the PARs for male samples), once per sample -> per model: call_variants ->
             postprocess_variants                                                                   [rd]
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from typing import Optional

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "dvtools.py")
CTR = "/svs"
REF_CTR = CTR + "/ref/GRCh38.fa.gz"
BASE_MODEL = "/opt/models/wgs"
CHANNELS = "read_base,base_quality,mapping_quality,strand,read_supports_variant,base_differs_from_ref,insert_size"
# GRCh38 pseudo-autosomal regions (0-based BED): diploid in males (standard mode, --par_regions_bed)
PAR_BED = "chrX\t10000\t2781479\nchrX\t155701382\t156030895\nchrY\t10000\t2781479\nchrY\t56887902\t57217415\n"


class DVError(RuntimeError):
    pass


def _inputs_key(task_dir: str, *parts) -> str:
    """Identity of what make_examples ran on: sha256 of each input file under the task dir (plain values as is),
    so examples prepared for an earlier build under the same exchange name are never reused."""
    import hashlib
    h = hashlib.sha256()
    for p in parts:
        f = os.path.join(task_dir, p) if isinstance(p, str) and p else None
        if f and os.path.isfile(f):
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
        else:
            h.update(repr(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()


def _done(d: str, key: str) -> bool:
    try:
        with open(os.path.join(d, "done.json")) as fh:
            return json.load(fh).get("inputs") == key
    except (OSError, ValueError):
        return False


@dataclass
class DVRuntime:
    backend: str = "chroot"              # chroot | docker
    root: str = "/agent/dv-root"          # chroot: rootfs; docker: unused
    image: str = "google/deepvariant:1.10.0@sha256:962e5a83b1d76aae6990625d47102785f791603f2138aa1fa9aa4fb6a2eecbe6"
    exchange: str = ""                   # host dir mapped to /svs (chroot default: <root>/svs)
    threads: int = 16
    batch_size: int = 32
    min_len: int = 30                    # SV-sized candidate filter (== MatchParams.sizefilt)
    timeout_s: int = 3600
    candidates: str = "anchored"         # anchored (v4): task candidates (truth + decoys) | discover: niome SV
    postprocess: str = "argmax"          # argmax (v4): dvtools cvo2vcf, the model's genotype as-is | dv:
                                         # postprocess_variants (forces ./. on AD=0 sites, resolves overlaps)
    ref_host: str = ""                   # host reference FASTA (set by stage_reference)

    def __post_init__(self):
        if not self.exchange:
            self.exchange = os.path.join(self.root, "svs") if self.backend == "chroot" else "/tmp/svs-exchange"
        self.exchange = os.path.abspath(self.exchange)
        os.makedirs(self.exchange, exist_ok=True)

    # ---- path mapping -------------------------------------------------------------------------
    def host(self, rel: str) -> str:
        return os.path.join(self.exchange, rel)

    @staticmethod
    def ctr(rel: str) -> str:
        return CTR + "/" + rel

    def _env(self) -> dict:
        n = str(self.threads)
        return {"HOME": "/tmp", "TMPDIR": "/tmp", "PATH": "/usr/local/bin:/usr/bin:/bin:/opt/deepvariant/bin",
                "TF_USE_LEGACY_KERAS": "1", "TF_ENABLE_ONEDNN_OPTS": "0", "TF_CPP_MIN_LOG_LEVEL": "2",
                "TF_NUM_INTRAOP_THREADS": n, "TF_NUM_INTEROP_THREADS": "1", "OMP_NUM_THREADS": n,
                "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": ""}

    def run(self, argv: list[str], log: Optional[str] = None, timeout: Optional[int] = None) -> None:
        env = self._env()
        if self.backend == "chroot":
            if not os.path.isdir(os.path.join(self.root, "opt", "deepvariant")):
                raise DVError(f"no DeepVariant rootfs at {self.root}")
            os.makedirs(os.path.join(self.root, CTR.lstrip("/")), exist_ok=True)
            if os.path.realpath(os.path.join(self.root, CTR.lstrip("/"))) != os.path.realpath(self.exchange):
                raise DVError("chroot backend needs exchange == <root>/svs")
            cmd = ["chroot", self.root, "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in env.items()], *argv]
        elif self.backend == "docker":
            cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "4g", "-u", f"{os.getuid()}:{os.getgid()}",
                   "-v", f"{self.exchange}:{CTR}", *sum((["-e", f"{k}={v}"] for k, v in env.items()), []),
                   self.image, *argv]
        else:
            raise DVError(f"unknown backend {self.backend}")
        out = open(log, "ab") if log else subprocess.DEVNULL
        try:
            r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, timeout=timeout or self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise DVError(f"{os.path.basename(argv[0])} timed out") from e
        finally:
            if log:
                out.close()
        if r.returncode != 0:
            raise DVError(f"{os.path.basename(argv[0])} exited {r.returncode}" + (f" (log {log})" if log else ""))

    def dvtools(self, *args: str, log: Optional[str] = None, timeout: Optional[int] = None) -> None:
        dst = self.host("dvtools.py")
        if not os.path.exists(dst) or open(dst, "rb").read() != open(TOOLS, "rb").read():
            shutil.copyfile(TOOLS, dst)
        self.run(["python3", self.ctr("dvtools.py"), *args], log=log, timeout=timeout)

    def stage_reference(self, fasta: str) -> None:
        self.ref_host = fasta
        d = self.host("ref")
        os.makedirs(d, exist_ok=True)
        for ext in ("", ".fai", ".gzi"):
            src, dst = fasta + ext, os.path.join(d, "GRCh38.fa.gz" + ext)
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
                tmp = dst + ".tmp"
                if os.path.exists(tmp):
                    os.remove(tmp)
                try:
                    os.link(os.path.realpath(src), tmp)
                except OSError:
                    shutil.copyfile(src, tmp)
                os.replace(tmp, dst)

    # ---- per sample (task.json) ----------------------------------------------------------------
    def prepare_sample(self, task_dir: str, sample: dict, name: str, mode: str, options: Optional[dict] = None,
                       log: Optional[str] = None) -> str:
        """make_examples for one sample of a task (task.json ``samples`` entry) in ``mode``; once per sample,
        shared by every model. Returns the exchange-relative directory."""
        options = options or {}
        if mode == "anchored":
            return self.prepare_task(task_dir, name, log=log, bam=sample["bam"], regions=sample["regions"],
                                     candidates=sample["candidates"], min_len=options.get("min_len"))
        if mode != "standard":
            raise DVError(f"unknown call mode {mode!r}")
        rel = f"tasks/{name}"
        d = self.host(rel)
        key = _inputs_key(task_dir, sample["bam"], sample["regions"], mode, sample.get("sex"))
        if _done(d, key):
            return rel
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        self._copy_inputs(task_dir, d, sample["bam"], sample["regions"])
        c = lambda f: self.ctr(f"{rel}/{f}")  # noqa: E731
        t0 = time.time()
        self.run(["/opt/deepvariant/bin/make_examples", "--mode", "calling", "--ref", REF_CTR,
                  "--reads", c("reads.bam"), "--examples", c("examples.tfrecord.gz"), "--regions", c("regions.bed"),
                  "--checkpoint", BASE_MODEL, "--checkpoint_json", BASE_MODEL + "/model.example_info.json",
                  "--nocall_small_model_examples", "--sample_name", sample["id"],
                  *self._ploidy_args(rel, sample), "--task", "0"], log=log)
        with open(os.path.join(d, "done.json"), "w") as fh:
            json.dump({"seconds": round(time.time() - t0, 1), "mode": mode, "sample": sample["id"],
                       "sex": sample.get("sex"), "inputs": key}, fh)
        return rel

    def call_sample(self, rel: str, model_rel: Optional[str], out_vcf: str, mode: str, sample: dict,
                    log: Optional[str] = None) -> str:
        """One model on one prepared sample -> out_vcf (host path, bgzipped)."""
        if mode == "anchored":
            return self.call(rel, model_rel, out_vcf, log=log, postprocess="argmax")
        if mode != "standard":
            raise DVError(f"unknown call mode {mode!r}")
        tag = os.path.basename(model_rel) if model_rel else "stock"
        run_rel = f"{rel}/run_{tag}"
        d = self.host(run_rel)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        try:
            if not _has_records(self.host(f"{rel}/examples.tfrecord.gz")):
                _empty_vcf(out_vcf, os.path.join(self.host(rel), "reads.bam"), sample["id"])
                return out_vcf
            ckpt = self.ctr(f"{model_rel}/ckpt/model") if model_rel else BASE_MODEL
            self.run(["/opt/deepvariant/bin/call_variants", "--outfile",
                      self.ctr(f"{run_rel}/cv-00000-of-00001.tfrecord.gz"),
                      "--examples", self.ctr(f"{rel}/examples.tfrecord.gz"), "--checkpoint", ckpt,
                      "--batch_size", str(self.batch_size)], log=log)
            self.run(["/opt/deepvariant/bin/postprocess_variants", "--ref", REF_CTR,
                      "--infile", self.ctr(f"{run_rel}/cv@1.tfrecord.gz"), "--outfile", self.ctr(f"{run_rel}/out.vcf.gz"),
                      "--cpus", "0", "--checkpoint_json", BASE_MODEL + "/model.example_info.json",
                      "--sample_name", sample["id"], *self._ploidy_args(rel, sample)], log=log)
            shutil.copyfile(os.path.join(d, "out.vcf.gz"), out_vcf)
            if os.path.exists(os.path.join(d, "out.vcf.gz.tbi")):
                shutil.copyfile(os.path.join(d, "out.vcf.gz.tbi"), out_vcf + ".tbi")
            return out_vcf
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def _ploidy_args(self, rel: str, sample: dict) -> list[str]:
        """Male samples: chrX and chrY are haploid outside the pseudo-autosomal regions."""
        if sample.get("sex") != "male":
            return []
        par = self.host(f"{rel}/par.bed")
        if not os.path.exists(par):
            with open(par, "w") as fh:
                fh.write(PAR_BED)
        return ["--haploid_contigs", "chrX,chrY", "--par_regions_bed", self.ctr(f"{rel}/par.bed")]

    @staticmethod
    def _copy_inputs(task_dir: str, d: str, bam: str, regions: str) -> None:
        shutil.copyfile(os.path.join(task_dir, bam), os.path.join(d, "reads.bam"))
        idx = next((os.path.join(task_dir, bam + x) for x in (".bai", ".csi")
                    if os.path.exists(os.path.join(task_dir, bam + x))), None)
        if idx is None:
            raise DVError(f"{bam} has no index")
        shutil.copyfile(idx, os.path.join(d, "reads.bam" + idx[-4:]))
        shutil.copyfile(os.path.join(task_dir, regions), os.path.join(d, "regions.bed"))

    # ---- task (anchored; also training examples) -----------------------------------------------
    def prepare_task(self, task_dir: str, name: str, log: Optional[str] = None,
                     truth: Optional[str] = None, confident: Optional[str] = None, bam: str = "public/reads.bam",
                     regions: str = "public/regions.bed", candidates: str = "private/candidates.vcf.gz",
                     min_len: Optional[int] = None) -> str:
        """Candidates + make_examples on a task's public reads (calling mode, or training mode when
        ``truth`` is given), then keep SV-sized sites. Returns the exchange-relative task dir.

        candidates == "discover": ``genome.discover`` proposes SV candidates from the
        reads and make_examples imports them (vcf_candidate_importer). In training mode the candidates
        are labeled by matching them to ``truth`` (``discover.label_candidates``)."""
        rel = f"tasks/{name}"
        d = self.host(rel)
        min_len = self.min_len if min_len is None else int(min_len)
        key = _inputs_key(task_dir, bam, regions, candidates,
                          truth, confident, min_len)
        if _done(d, key):
            return rel
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        self._copy_inputs(task_dir, d, bam, regions)
        c = lambda f: self.ctr(f"{rel}/{f}")  # noqa: E731
        argv = ["/opt/deepvariant/bin/make_examples", "--ref", REF_CTR, "--reads", c("reads.bam"),
                "--examples", c("all.tfrecord.gz"), "--regions", c("regions.bed"), "--checkpoint", BASE_MODEL,
                "--channel_list", CHANNELS, "--task", "0"]
        t0 = time.time()
        meta = {}
        if self.candidates == "anchored":       # v4: truth + decoys written by the task builder
            src = os.path.join(task_dir, candidates)
            if not os.path.exists(src):
                raise DVError(f"{task_dir} has no {candidates} (built before protocol v4: regenerate it)")
            cand = os.path.join(d, "candidates.vcf.gz")
            for ext in ("", ".tbi"):
                shutil.copyfile(src + ext, cand + ext)
            with gzip.open(cand, "rt") as fh:
                meta["candidates"] = sum(1 for line in fh if not line.startswith("#"))
            argv += ["--variant_caller", "vcf_candidate_importer"]
            if truth:
                from ..components.sv.genome.discover import label_candidates
                meta.update(label_candidates(cand, truth, confident, os.path.join(d, "truth.vcf.gz")))
        elif self.candidates == "discover":
            from ..components.sv.genome.discover import discover_task, label_candidates
            if not self.ref_host:
                raise DVError("stage_reference() must run before prepare_task()")
            cand = os.path.join(d, "candidates.vcf.gz")
            meta["candidates"] = discover_task(os.path.join(d, "reads.bam"), self.ref_host,
                                               os.path.join(d, "regions.bed"), cand, min_len)
            argv += ["--variant_caller", "vcf_candidate_importer"]
            if truth:
                meta.update(label_candidates(cand, truth, confident, os.path.join(d, "truth.vcf.gz")))
        elif self.candidates != "dv":
            raise DVError(f"unknown candidate mode {self.candidates!r}")
        elif truth:
            shutil.copyfile(truth, os.path.join(d, "truth.vcf.gz"))
            if os.path.exists(truth + ".tbi"):
                shutil.copyfile(truth + ".tbi", os.path.join(d, "truth.vcf.gz.tbi"))
        if truth:
            shutil.copyfile(confident, os.path.join(d, "confident.bed"))
            argv += ["--mode", "training", "--truth_variants", c("truth.vcf.gz"),
                     "--confident_regions", c("confident.bed")]
        else:
            if self.candidates in ("anchored", "discover"):
                argv += ["--proposed_variants", c("candidates.vcf.gz")]
            argv += ["--mode", "calling", "--checkpoint_json", BASE_MODEL + "/model.example_info.json",
                     "--nocall_small_model_examples", "--sample_name", "SAMPLE"]
        self.run(argv, log=log)
        self.dvtools("filter", c("all.tfrecord.gz"), c("sv.tfrecord.gz"), str(min_len), log=log)
        for f in os.listdir(d):
            if f.startswith("all.tfrecord.gz") and not f.endswith(".example_info.json"):
                os.remove(os.path.join(d, f))
        info = os.path.join(d, "all.tfrecord.gz.example_info.json")
        if os.path.exists(info):
            shutil.copyfile(info, os.path.join(d, "sv.tfrecord.gz.example_info.json"))
        with open(os.path.join(d, "done.json"), "w") as fh:
            json.dump({"seconds": round(time.time() - t0, 1), **meta, "inputs": key}, fh)
        return rel

    def n_examples(self, rel: str) -> int:
        return os.path.getsize(self.host(f"{rel}/sv.tfrecord.gz")) if os.path.exists(self.host(f"{rel}/sv.tfrecord.gz")) else 0

    # ---- model --------------------------------------------------------------------------------
    def install_weights(self, npz_path: str, key: str, log: Optional[str] = None) -> str:
        """npz (validated host-side) -> keras checkpoint built from the image's own code."""
        rel = f"models/{key}"
        d = self.host(rel)
        if os.path.exists(os.path.join(d, "ckpt", "model.index")):
            return rel
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        shutil.copyfile(npz_path, os.path.join(d, "w.npz"))
        os.chmod(os.path.join(d, "w.npz"), 0o600)
        self.dvtools("npz2ckpt", self.ctr(f"{rel}/w.npz"), self.ctr(f"{rel}/ckpt"), log=log)
        os.remove(os.path.join(d, "w.npz"))
        return rel

    def remove_model(self, key: str) -> None:
        shutil.rmtree(self.host(f"models/{key}"), ignore_errors=True)

    def call(self, task_rel: str, model_rel: Optional[str], out_vcf: str, log: Optional[str] = None,
             postprocess: Optional[str] = None) -> str:
        """call_variants + postprocess_variants on the task's SV-sized examples; ``model_rel`` None
        = the stock saved model. Writes out_vcf (host path, bgzipped)."""
        postprocess = postprocess or self.postprocess
        tag = os.path.basename(model_rel) if model_rel else "stock"
        rel = f"{task_rel}/run_{tag}"
        d = self.host(rel)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        try:
            if os.path.getsize(self.host(f"{task_rel}/sv.tfrecord.gz")) <= 64 and not _has_records(self.host(f"{task_rel}/sv.tfrecord.gz")):
                _empty_vcf(out_vcf, os.path.join(self.host(task_rel), "reads.bam"))
                return out_vcf
            ckpt = self.ctr(f"{model_rel}/ckpt/model") if model_rel else BASE_MODEL
            self.run(["/opt/deepvariant/bin/call_variants", "--outfile", self.ctr(f"{rel}/cv-00000-of-00001.tfrecord.gz"),
                      "--examples", self.ctr(f"{task_rel}/sv.tfrecord.gz"), "--checkpoint", ckpt,
                      "--batch_size", str(self.batch_size)], log=log)
            if postprocess == "argmax":
                import pysam
                self.dvtools("cvo2vcf", self.ctr(f"{rel}/cv-00000-of-00001.tfrecord.gz"), REF_CTR + ".fai",
                             self.ctr(f"{rel}/out.vcf"), log=log)
                pysam.tabix_compress(os.path.join(d, "out.vcf"), out_vcf, force=True)
                pysam.tabix_index(out_vcf, preset="vcf", force=True)
                return out_vcf
            if postprocess != "dv":
                raise DVError(f"unknown postprocess mode {postprocess!r}")
            self.run(["/opt/deepvariant/bin/postprocess_variants", "--ref", REF_CTR,
                      "--infile", self.ctr(f"{rel}/cv@1.tfrecord.gz"), "--outfile", self.ctr(f"{rel}/out.vcf.gz"),
                      "--cpus", "1", "--checkpoint_json", BASE_MODEL + "/model.example_info.json",
                      "--regions", self.ctr(f"{task_rel}/regions.bed"), "--sample_name", "SAMPLE"], log=log)
            shutil.copyfile(os.path.join(d, "out.vcf.gz"), out_vcf)
            return out_vcf
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def export_base(self, out_npz: str, log: Optional[str] = None) -> str:
        self.dvtools("export-base", self.ctr("base.npz"), log=log)
        shutil.move(self.host("base.npz"), out_npz)
        return out_npz

    def finetune(self, example_rels: list[str], init_npz: str, out_npz: str, steps=200, lr=1e-4, batch=8,
                 seed=0, train_from="mixed9", val_rels: Optional[list[str]] = None,
                 log: Optional[str] = None, save_every: int = 0) -> str:
        """``val_rels``: held-out labeled tasks, scored during training but never trained on.
        ``save_every`` > 0 also writes ``<out_npz stem>.step<N>.npz`` every N steps (learning curves)."""
        overlap = set(example_rels) & set(val_rels or ())
        if overlap:
            raise ValueError(f"validation tasks overlap training tasks: {sorted(overlap)}")
        tag = uuid.uuid4().hex[:12]                 # unique: several runs may share one DV root
        init_rel, out_rel = f"ft_init_{tag}.npz", f"ft_out_{tag}.npz"
        shutil.copyfile(init_npz, self.host(init_rel))
        ex = ",".join(self.ctr(f"{r}/sv.tfrecord.gz") for r in example_rels)
        val = ",".join(self.ctr(f"{r}/sv.tfrecord.gz") for r in (val_rels or ()))
        try:
            self.dvtools("finetune", ex, self.ctr(init_rel), self.ctr(out_rel), str(steps), str(lr), str(batch),
                         str(self.min_len), str(seed), train_from, val, str(save_every), log=log,
                         timeout=max(self.timeout_s, 7 * 24 * 3600))   # training is not a scoring step
            shutil.move(self.host(out_rel), out_npz)
            stem = out_rel[:-4]
            for f in sorted(os.listdir(self.exchange)):
                if f.startswith(stem + ".step") and f.endswith(".npz"):
                    shutil.move(self.host(f), out_npz[:-4] + f[len(stem):])
        finally:
            for rel in (init_rel, out_rel):
                if os.path.exists(self.host(rel)):
                    os.remove(self.host(rel))
            for f in os.listdir(self.exchange):         # checkpoints left by a failed run
                if f.startswith(out_rel[:-4] + ".step"):
                    os.remove(self.host(f))
        return out_npz


def _has_records(path: str) -> bool:
    import gzip
    try:
        with gzip.open(path, "rb") as fh:
            return len(fh.read(16)) > 0
    except OSError:
        return False


def _empty_vcf(out_vcf: str, bam: str, sample: str = "SAMPLE") -> None:
    import pysam
    with pysam.AlignmentFile(bam, "rb") as b:
        contigs = [(sq["SN"], sq["LN"]) for sq in b.header.to_dict().get("SQ", [])]
    tmp = out_vcf[:-3] if out_vcf.endswith(".gz") else out_vcf + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        for n, ln in contigs:
            fh.write(f"##contig=<ID={n},length={ln}>\n")
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\n")
    pysam.tabix_compress(tmp, out_vcf, force=True)
    os.remove(tmp)
