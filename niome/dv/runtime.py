"""Run the pinned DeepVariant image: shared candidate generation per task, one call per model.

Two backends execute the same commands inside google/deepvariant:1.10.0:
  docker   docker run --rm --network none -v <exchange>:/svs <image@digest> ...
  chroot   chroot <rootfs> ... (an unpacked copy of the image; scripts/deepvariant/pull_image.py)

All files move through one exchange directory (host path <-> /svs inside the image). The miner's
weights never become code: dvtools.py npz2ckpt rebuilds DeepVariant's own InceptionV3 from the
trusted image and only assigns the tensors.

Evaluation per task:  make_examples (stock calling flags, once) -> filter to SV-sized sites (once)
                      -> per model: npz2ckpt -> call_variants -> postprocess_variants -> VCF.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "dvtools.py")
CTR = "/svs"
REF_CTR = CTR + "/ref/GRCh38.fa.gz"
BASE_MODEL = "/opt/models/wgs"
CHANNELS = "read_base,base_quality,mapping_quality,strand,read_supports_variant,base_differs_from_ref,insert_size"


class DVError(RuntimeError):
    pass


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

    def dvtools(self, *args: str, log: Optional[str] = None) -> None:
        dst = self.host("dvtools.py")
        if not os.path.exists(dst) or open(dst, "rb").read() != open(TOOLS, "rb").read():
            shutil.copyfile(TOOLS, dst)
        self.run(["python3", self.ctr("dvtools.py"), *args], log=log)

    def stage_reference(self, fasta: str) -> None:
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

    # ---- task ---------------------------------------------------------------------------------
    def prepare_task(self, task_dir: str, name: str, log: Optional[str] = None,
                     truth: Optional[str] = None, confident: Optional[str] = None) -> str:
        """Stock calling-mode make_examples (or training mode when ``truth`` is given) on a task's
        public reads, then keep SV-sized sites. Returns the exchange-relative task dir."""
        rel = f"tasks/{name}"
        d = self.host(rel)
        if os.path.exists(os.path.join(d, "done.json")):
            return rel
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        pub = os.path.join(task_dir, "public") if os.path.isdir(os.path.join(task_dir, "public")) else task_dir
        for f in ("reads.bam", "reads.bam.bai", "regions.bed"):
            shutil.copyfile(os.path.join(pub, f), os.path.join(d, f))
        c = lambda f: self.ctr(f"{rel}/{f}")  # noqa: E731
        argv = ["/opt/deepvariant/bin/make_examples", "--ref", REF_CTR, "--reads", c("reads.bam"),
                "--examples", c("all.tfrecord.gz"), "--regions", c("regions.bed"), "--checkpoint", BASE_MODEL,
                "--channel_list", CHANNELS, "--task", "0"]
        if truth:
            shutil.copyfile(truth, os.path.join(d, "truth.vcf.gz"))
            if os.path.exists(truth + ".tbi"):
                shutil.copyfile(truth + ".tbi", os.path.join(d, "truth.vcf.gz.tbi"))
            shutil.copyfile(confident, os.path.join(d, "confident.bed"))
            argv += ["--mode", "training", "--truth_variants", c("truth.vcf.gz"),
                     "--confident_regions", c("confident.bed")]
        else:
            argv += ["--mode", "calling", "--checkpoint_json", BASE_MODEL + "/model.example_info.json",
                     "--nocall_small_model_examples", "--sample_name", "SAMPLE"]
        t0 = time.time()
        self.run(argv, log=log)
        self.dvtools("filter", c("all.tfrecord.gz"), c("sv.tfrecord.gz"), str(self.min_len), log=log)
        for f in os.listdir(d):
            if f.startswith("all.tfrecord.gz") and not f.endswith(".example_info.json"):
                os.remove(os.path.join(d, f))
        info = os.path.join(d, "all.tfrecord.gz.example_info.json")
        if os.path.exists(info):
            shutil.copyfile(info, os.path.join(d, "sv.tfrecord.gz.example_info.json"))
        with open(os.path.join(d, "done.json"), "w") as fh:
            json.dump({"seconds": round(time.time() - t0, 1)}, fh)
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

    def call(self, task_rel: str, model_rel: Optional[str], out_vcf: str, log: Optional[str] = None) -> str:
        """call_variants + postprocess_variants on the task's SV-sized examples; ``model_rel`` None
        = the stock saved model. Writes out_vcf (host path, bgzipped)."""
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
                 seed=0, train_from="mixed9", log: Optional[str] = None) -> str:
        shutil.copyfile(init_npz, self.host("ft_init.npz"))
        ex = ",".join(self.ctr(f"{r}/sv.tfrecord.gz") for r in example_rels)
        self.dvtools("finetune", ex, self.ctr("ft_init.npz"), self.ctr("ft_out.npz"), str(steps), str(lr), str(batch),
                     str(self.min_len), str(seed), train_from, log=log)
        shutil.move(self.host("ft_out.npz"), out_npz)
        os.remove(self.host("ft_init.npz"))
        return out_npz


def _has_records(path: str) -> bool:
    import gzip
    try:
        with gzip.open(path, "rb") as fh:
            return len(fh.read(16)) > 0
    except OSError:
        return False


def _empty_vcf(out_vcf: str, bam: str) -> None:
    import pysam
    with pysam.AlignmentFile(bam, "rb") as b:
        contigs = [(sq["SN"], sq["LN"]) for sq in b.header.to_dict().get("SQ", [])]
    tmp = out_vcf[:-3] if out_vcf.endswith(".gz") else out_vcf + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        for n, ln in contigs:
            fh.write(f"##contig=<ID={n},length={ln}>\n")
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
    pysam.tabix_compress(tmp, out_vcf, force=True)
    os.remove(tmp)
