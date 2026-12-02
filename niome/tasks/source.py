"""Where an epoch's hidden evaluation task comes from.

Every validator builds the task from the public seed (hash of the block after close). Inputs are
pinned: resource sha256s (config.RESOURCE_SHA256), minimap2 version, windows-mode alignment. Honest
validators produce byte-identical tasks.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile

from ..config import MINIMAP2, MINIMAP2_VERSION, PROTOCOL_VERSION, RESOURCE_SHA256, Config

TASK_FILES = (
    "task.json",
    "public/reads.bam", "public/reads.bam.bai", "public/regions.bed", "public/task.json",
    "private/truth.vcf.gz", "private/truth.vcf.gz.tbi", "private/confident.bed",
    "private/strata.json", "private/windows.json",
    "private/candidates.vcf.gz", "private/candidates.vcf.gz.tbi",
)
REQUIRED = {"public/reads.bam", "public/reads.bam.bai", "public/regions.bed", "private/truth.vcf.gz",
            "private/confident.bed", "private/candidates.vcf.gz", "private/candidates.vcf.gz.tbi"}


class TaskSourceError(RuntimeError):
    pass


# ---------------------------------------------------------------- pinning

def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_resources(cfg: Config, log=print) -> None:
    """Refuse to build tasks or labels from anything but the pinned resource files."""
    p = cfg.paths
    files = {"reference": p.reference, "reference.fai": p.reference + ".fai", "reference.gzi": p.reference + ".gzi",
             "difficult_bed": p.difficult_bed, "mendelian_bed": p.mendelian_bed, "clinvar_sv": p.clinvar_sv}
    bad = []
    for k, path in files.items():
        if not os.path.exists(path):
            bad.append(f"{k}: missing ({path})")
        elif sha256_path(path) != RESOURCE_SHA256[k]:
            bad.append(f"{k}: sha256 mismatch ({path})")
    if bad:
        raise TaskSourceError("resources do not match the protocol pins: " + "; ".join(bad))
    log("[resources] all pinned resources verified", flush=True)


def verify_minimap2() -> None:
    try:
        v = subprocess.run([MINIMAP2, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise TaskSourceError(f"minimap2 not runnable: {e}") from None
    if v != MINIMAP2_VERSION:
        raise TaskSourceError(f"minimap2 {v!r} != pinned {MINIMAP2_VERSION}")


# ---------------------------------------------------------------- task digest

def pack_task(task_dir: str) -> bytes:
    """Deterministic tarball of a task directory (fixed order, mtimes, owners); used for the task digest."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for rel in sorted(TASK_FILES):
            p = os.path.join(task_dir, rel)
            if not os.path.exists(p):
                if rel in REQUIRED:
                    raise TaskSourceError(f"task lacks {rel}")
                continue
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = os.path.getsize(p), 0, 0o644, 0, 0, "", ""
            with open(p, "rb") as fh:
                tf.addfile(ti, fh)
    return buf.getvalue()


# ---------------------------------------------------------------- resolve an epoch's task

def get_task(chain, cfg: Config, epoch: int, seed: str, close_block: int, task_dir: str, key=None, me: str = "",
             allow_file: bool = False, log=print) -> dict:
    """Build (or reuse) the task for ``epoch`` in ``task_dir``; returns {"source", "seed", "digest"}.
    chain, epoch, close_block, key, me and allow_file are unused now; they stay so existing callers work."""
    meta = os.path.join(task_dir, "source.json")
    if os.path.exists(meta) and os.path.exists(os.path.join(task_dir, "private", "confident.bed")):
        with open(meta) as fh:
            return json.load(fh)
    from ..genome.task import build_task
    verify_minimap2()
    build_task(seed, task_dir, cfg, log=log)
    info = {"source": "local", "seed": seed, "digest": hashlib.sha256(pack_task(task_dir)).hexdigest()}
    with open(meta, "w") as fh:
        json.dump(info, fh)
    return info


def task_fingerprint_ok(task_dir: str) -> bool:
    try:
        with open(os.path.join(task_dir, "task.json")) as fh:
            return json.load(fh).get("protocol") == PROTOCOL_VERSION
    except (OSError, ValueError):
        return False