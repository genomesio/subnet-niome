"""Deterministic randomness derived from a public seed (block hash)."""
from __future__ import annotations

import hashlib

import os
import numpy as np


def derive(seed: str, *labels) -> bytes:
    h = hashlib.sha256(seed.encode())
    for lab in labels:
        h.update(b"\x00" + str(lab).encode())
    return h.digest()


def rng(seed: str, *labels) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(derive(seed, *labels)[:16], "big"))


def task_seed(block_hash: str, epoch: int, protocol: int, salt: str = "") -> str:
    """Task seed for an epoch: only knowable once the post-deadline block is produced."""
    if salt == "":
        salt = os.environ.get("NIOME_TASK_SALT", "")

    return derive(block_hash.lower().removeprefix("0x"), "niome-task", epoch, protocol, salt).hex()
