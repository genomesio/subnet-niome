"""File-backed mock chain for local epochs and tests.

Models the parts of subtensor the subnet depends on: a block counter, block hashes, registered
neurons (with registration block and owner coldkey), TAO transfers (one extrinsic per transfer),
per-channel plain commitments with full history (so reads at a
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
from .base import CommitRecord, Neuron, TransferRecord


def _active(n: dict, block: int) -> bool:
    return n.get("registered", 0) <= block and (n.get("deregistered") is None or n["deregistered"] > block)


class MockWallet:
    def __init__(self, hotkey: str, coldkey: Optional[str] = None):
        self.hotkey_ss58 = hotkey
        self.coldkey_ss58 = coldkey or default_coldkey(hotkey)


def default_coldkey(hotkey: str) -> str:
    return f"cold:{hotkey}"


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
    def register(self, hotkey: str, validator: bool = False, stake: float = 0.0,
                 coldkey: Optional[str] = None) -> int:
        with self._state(write=True) as st:
            for n in st["neurons"]:
                if n["hotkey"] == hotkey and n.get("deregistered") is None:
                    return n["uid"]
            uid = 1 + max((n["uid"] for n in st["neurons"]), default=-1)
            st["neurons"].append({"uid": uid, "hotkey": hotkey, "validator_permit": validator, "stake": stake,
                                  "registered": st["block"], "coldkey": coldkey or default_coldkey(hotkey)})
            return uid

    def replace(self, uid: int, hotkey: str, validator: bool = False, stake: float = 0.0) -> int:
        """Deregister whoever holds ``uid`` now and register ``hotkey`` in its place (reads at earlier
        blocks still see the old holder)."""
        with self._state(write=True) as st:
            for n in st["neurons"]:
                if n["uid"] == uid and n.get("deregistered") is None:
                    n["deregistered"] = st["block"]
            st["neurons"].append({"uid": uid, "hotkey": hotkey, "validator_permit": validator, "stake": stake,
                                  "registered": st["block"], "coldkey": default_coldkey(hotkey)})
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

    def state_available(self, block: int) -> bool:
        return True

    def neurons(self, block: Optional[int] = None) -> list[Neuron]:
        with self._state() as st:
            b = st["block"] if block is None else block
            return [Neuron(n["uid"], n["hotkey"], n["validator_permit"], n["stake"])
                    for n in st["neurons"] if _active(n, b)]

    def commit(self, wallet, data: str, channel: int = 0) -> None:
        hk = wallet.hotkey_ss58
        if len(data.encode()) > MAX_COMMIT_BYTES:
            raise ValueError("commitment too large")
        with self._state(write=True) as st:
            if not any(n["hotkey"] == hk and _active(n, st["block"]) for n in st["neurons"]):
                raise PermissionError("hotkey not registered")
            st["commitments"].setdefault(str(channel), {}).setdefault(hk, []).append(
                {"block": st["block"], "data": data})

    def commitments(self, channel: int = 0, block: Optional[int] = None) -> list[CommitRecord]:
        """Latest commitment per hotkey as of ``block`` (default: head)."""
        with self._state() as st:
            b = st["block"] if block is None else block
            uid = {n["hotkey"]: n["uid"] for n in st["neurons"] if _active(n, b)}
            out = []
            for hk, hist in st["commitments"].get(str(channel), {}).items():
                if hk not in uid:
                    continue
                seen = [c for c in hist if c["block"] <= b]
                if seen:
                    out.append(CommitRecord(hk, uid[hk], seen[-1]["block"], seen[-1]["data"], channel))
            return sorted(out, key=lambda r: (r.commit_block, r.hotkey))

    def commitments_in_window(self, channel: int, start_block: int, end_block: int,
                              first: bool = True) -> list[CommitRecord]:
        """First or latest commitment per hotkey in the inclusive block range."""
        if start_block > end_block:
            return []
        with self._state() as st:
            uid = {n["hotkey"]: n["uid"] for n in st["neurons"] if _active(n, end_block)}
            out = []
            for hk, hist in st["commitments"].get(str(channel), {}).items():
                if hk not in uid:
                    continue
                matches = sorted((c for c in hist if start_block <= c["block"] <= end_block),
                                 key=lambda c: c["block"])
                if matches:
                    c = matches[0] if first else matches[-1]
                    out.append(CommitRecord(hk, uid[hk], c["block"], c["data"], channel))
            return sorted(out, key=lambda r: (r.commit_block, r.hotkey))

    def set_weights(self, wallet, uids, weights, version_key: int = 0) -> None:
        with self._state(write=True) as st:
            row = {"block": st["block"], "uids": list(map(int, uids)), "weights": list(map(float, weights)),
                   "version": version_key}
            st["weights"][wallet.hotkey_ss58] = row
            st.setdefault("weights_history", {}).setdefault(wallet.hotkey_ss58, []).append(row)

    def _row(self, st, hotkey: str, block: Optional[int]):
        b = st["block"] if block is None else block
        rows = [r for r in st.get("weights_history", {}).get(hotkey, []) if r["block"] <= b]
        return rows[-1] if rows else None

    def weights_of(self, hotkey: str, block: Optional[int] = None) -> dict[int, float]:
        with self._state() as st:
            r = self._row(st, hotkey, block)
            if not r or sum(r["weights"]) <= 0:
                return {}
            tot = sum(r["weights"])
            return {u: w / tot for u, w in zip(r["uids"], r["weights"]) if w > 0}

    def last_weights_block(self, hotkey: str, block: Optional[int] = None) -> Optional[int]:
        with self._state() as st:
            r = self._row(st, hotkey, block)
            return r["block"] if r else None

    def transfer(self, wallet, dest: str, amount_rao: int) -> str:
        with self._state(write=True) as st:
            blk = st.setdefault("transfers", {}).setdefault(str(st["block"]), [])
            idx = len(blk) + 1                      # 0 is the timestamp inherent on a real chain
            blk.append({"idx": idx, "from": wallet.coldkey_ss58, "to": dest, "amount": int(amount_rao)})
            return f"{st['block']}-{idx}"

    def transfers(self, block: int, extrinsic_idx: int) -> list[TransferRecord]:
        with self._state() as st:
            return [TransferRecord(block, t["idx"], t["from"], t["to"], t["amount"])
                    for t in st.get("transfers", {}).get(str(block), []) if t["idx"] == extrinsic_idx]

    def owner_of(self, hotkey: str, block: Optional[int] = None) -> Optional[str]:
        with self._state() as st:
            b = st["block"] if block is None else block
            return next((n.get("coldkey", default_coldkey(hotkey)) for n in st["neurons"]
                         if n["hotkey"] == hotkey and _active(n, b)), None)

    def weights(self, hotkey: str):
        with self._state() as st:
            return st["weights"].get(hotkey)
