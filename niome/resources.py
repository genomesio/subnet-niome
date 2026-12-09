"""Pinned inputs: sha256 checks of resource files and version checks of external tools (shared by components)."""
from __future__ import annotations

import hashlib
import os
import subprocess

from .components.base import ComponentError
from .config import MINIMAP2, MINIMAP2_VERSION, RESOURCE_SHA256, Paths


def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_files(files: dict[str, tuple[str, str]], log=print, what: str = "resources") -> None:
    """files: name -> (path, pinned sha256). Raises ComponentError listing every missing or changed file."""
    bad = []
    for k, (path, want) in files.items():
        if not os.path.exists(path):
            bad.append(f"{k}: missing ({path})")
        elif sha256_path(path) != want:
            bad.append(f"{k}: sha256 mismatch ({path})")
    if bad:
        raise ComponentError(f"{what} do not match the protocol pins: " + "; ".join(bad))
    log(f"[resources] {len(files)} pinned {what} verified", flush=True)


def reference_files(paths: Paths) -> dict[str, tuple[str, str]]:
    """The pinned GRCh38 no-alt analysis set (bgzipped) and its indexes, used by every component."""
    r = paths.reference
    return {"reference": (r, RESOURCE_SHA256["reference"]), "reference.fai": (r + ".fai", RESOURCE_SHA256["reference.fai"]),
            "reference.gzi": (r + ".gzi", RESOURCE_SHA256["reference.gzi"])}


def verify_minimap2() -> None:
    try:
        v = subprocess.run([MINIMAP2, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ComponentError(f"minimap2 not runnable: {e}") from None
    if v != MINIMAP2_VERSION:
        raise ComponentError(f"minimap2 {v!r} != pinned {MINIMAP2_VERSION}")
