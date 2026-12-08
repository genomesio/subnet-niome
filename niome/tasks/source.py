"""Where an epoch's hidden evaluation task comes from.

The owner's validator builds the task with the configured task component (``config.ComponentSpec``) from the
public seed (hash of the block after close), so the task cannot be chosen in advance and can be re-derived
afterwards. The task digest (sha256 of the deterministic tar of the files listed in files.json) is published
with the epoch's leaderboard for audit.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile

from ..components.base import FILES_JSON, ComponentError, check_task_json, params_sha256, read_task
from ..config import PROTOCOL_VERSION, Config


class TaskSourceError(RuntimeError):
    pass


def verify_resources(cfg: Config, log=print) -> None:
    """Refuse to build tasks or labels from anything but the pinned inputs of the configured component."""
    comp, params = cfg.task_component()
    try:
        comp.verify_resources(params, log)
    except ComponentError as e:
        raise TaskSourceError(str(e)) from None


# ---------------------------------------------------------------- task digest

def pack_task(task_dir: str) -> bytes:
    """Deterministic tarball (fixed order, mtimes, owners) of every file listed in files.json, plus
    files.json itself; used for the task digest."""
    try:
        with open(os.path.join(task_dir, FILES_JSON)) as fh:
            files = json.load(fh)
    except (OSError, ValueError):
        raise TaskSourceError(f"task lacks a readable {FILES_JSON}") from None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for rel in [FILES_JSON] + list(files):
            p = os.path.join(task_dir, rel)
            if not os.path.isfile(p):
                raise TaskSourceError(f"task lacks {rel}")
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = os.path.getsize(p), 0, 0o644, 0, 0, "", ""
            with open(p, "rb") as fh:
                tf.addfile(ti, fh)
    return buf.getvalue()


def task_digest(task_dir: str) -> str:
    return hashlib.sha256(pack_task(task_dir)).hexdigest()


# ---------------------------------------------------------------- resolve an epoch's task

def get_task(chain, cfg: Config, epoch: int, seed: str, close_block: int, task_dir: str, key=None, me: str = "",
             allow_file: bool = False, log=print) -> dict:
    """Build (or reuse) the task for ``epoch`` in ``task_dir``; returns {"source", "seed", "digest", "component",
    "version", "params_sha256"}. chain, epoch, close_block, key, me and allow_file are unused; they stay so
    existing callers work."""
    comp, params = cfg.task_component()
    meta = os.path.join(task_dir, "source.json")
    if os.path.exists(meta):
        with open(meta) as fh:
            info = json.load(fh)
        if info.get("seed") == seed and info.get("params_sha256") == params_sha256(params) \
                and info.get("component") == comp.name and info.get("version") == comp.version:
            return info
    shutil.rmtree(task_dir, ignore_errors=True)       # a partial or stale build is never reused
    os.makedirs(task_dir)
    comp.verify_resources(params, log)
    comp.build(seed, task_dir, params, log=log)
    doc = read_task(task_dir)
    check_task_json(doc, task_dir)
    if doc["component"] != comp.name or doc["params_sha256"] != params_sha256(params) \
            or doc["protocol"] != PROTOCOL_VERSION:
        raise TaskSourceError("built task.json does not match the configured component, params or protocol")
    info = {"source": "local", "seed": seed, "digest": task_digest(task_dir), "component": comp.name,
            "version": comp.version, "params_sha256": params_sha256(params)}
    with open(meta, "w") as fh:
        json.dump(info, fh)
    return info


def task_fingerprint_ok(task_dir: str) -> bool:
    try:
        return read_task(task_dir).get("protocol") == PROTOCOL_VERSION
    except (OSError, ValueError):
        return False
