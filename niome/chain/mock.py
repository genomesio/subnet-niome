"""File-backed mock chain for local epochs and tests.

Models the parts of subtensor the subnet depends on: a block counter, block hashes, registered
neurons (with registration block), per-channel plain commitments with full history (so reads at a
past block see what the chain showed then) and set_weights. State lives in one JSON file so separate
miner and validator processes can share it.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from typing import Optional

from ..config import MAX_COMMIT_BYTES
from .base import CommitRecord, Neuron


class MockWallet:
    def __init__(self, hotkey: str):
        self.hotkey_ss58 = hotkey


class MockChain:
    def __init__(self, path: str, netuid: int = 1):
        self.path = path
        self.netuid = netuid
        if not os.path.exists(path):
            self._save({"block": 1, "neurons": [], "commitments": {}, "weights": {}})

    @contextmanager
    def _state(self, write=False):
        with open(self.path + ".lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            with open(self.path) as fh:
                st = json.load(fh)
            yield st
            if write:
                self._save(st)

    def _save(self, st):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(st, fh, indent=1)
        os.replace(tmp, self.path)

    # -- test/dev controls -------------------------------------------------
    def register(self, hotkey: str, validator: bool = False, stake: float = 0.0) -> int:
        with self._state(write=True) as st:
            for n in st["neurons"]:
                if n["hotkey"] == hotkey:
                    return n["uid"]
            uid = len(st["neurons"])
            st["neurons"].append({"uid": uid, "hotkey": hotkey, "validator_permit": validator, "stake": stake,
                                  "registered": st["block"]})
            return uid

    def advance(self, n: int = 1) -> int:
        with self._state(write=True) as st:
            st["block"] += n
            return st["block"]

    def set_block(self, b: int):
        with self._state(write=True) as st:
            st["block"] = b

    # -- Chain protocol ----------------------------------------------------
    def current_block(self) -> int:
        with self._state() as st:
            return st["block"]

    def block_hash(self, block: int) -> str:
        if block > self.current_block():
            raise ValueError(f"block {block} not yet produced")
        return "0x" + hashlib.sha256(f"mockchain:{self.netuid}:{block}".encode()).hexdigest()

    def neurons(self, block: Optional[int] = None) -> list[Neuron]:
        with self._state() as st:
            b = st["block"] if block is None else block
            return [Neuron(n["uid"], n["hotkey"], n["validator_permit"], n["stake"])
                    for n in st["neurons"] if n.get("registered", 0) <= b]

    def commit(self, wallet, data: str, channel: int = 0) -> None:
        hk = wallet.hotkey_ss58
        if len(data.encode()) > MAX_COMMIT_BYTES:
            raise ValueError("commitment too large")
        with self._state(write=True) as st:
            if not any(n["hotkey"] == hk for n in st["neurons"]):
                raise PermissionError("hotkey not registered")
            st["commitments"].setdefault(str(channel), {}).setdefault(hk, []).append(
                {"block": st["block"], "data": data})

    def commitments(self, channel: int = 0, block: Optional[int] = None) -> list[CommitRecord]:
        """Latest commitment per hotkey as of ``block`` (default: head)."""
        with self._state() as st:
            b = st["block"] if block is None else block
            uid = {n["hotkey"]: n["uid"] for n in st["neurons"] if n.get("registered", 0) <= b}
            out = []
            for hk, hist in st["commitments"].get(str(channel), {}).items():
                if hk not in uid:
                    continue
                seen = [c for c in hist if c["block"] <= b]
                if seen:
                    out.append(CommitRecord(hk, uid[hk], seen[-1]["block"], seen[-1]["data"], channel))
            return sorted(out, key=lambda r: (r.commit_block, r.hotkey))

    def set_weights(self, wallet, uids, weights, version_key: int = 0) -> None:
        with self._state(write=True) as st:
            st["weights"][wallet.hotkey_ss58] = {"block": st["block"], "uids": list(map(int, uids)),
                                                 "weights": list(map(float, weights)), "version": version_key}

    def weights(self, hotkey: str):
        with self._state() as st:
            return st["weights"].get(hotkey)
