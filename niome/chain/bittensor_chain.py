"""Bittensor v11 (intent API) adapter.

Head reads (metagraph, block hash, channel commitments) were exercised against finney in v2. Reads at a
past block go through ``SyncClient.at(block)`` (a snapshot pinned to that block); if the snapshot API is
unavailable the adapter falls back to head reads and keeps only commitments whose block is <= the
requested block. At-block reads and writes (SetChannelCommitment, SetWeights) follow the v11 API but
have not been executed against a live chain.

Channel commitments are read from storage, not through the ``channel_commitment`` read: bittensor 11.3.7
raises ValueError on records over 128 bytes (``BigRaw``, returned as text rather than hex), which every
svs3 commitment is.
"""
from __future__ import annotations

from typing import Optional

from .base import CommitRecord, Neuron

_NETUID_STRIDE = 4096   # channel storage index = mechid * stride + netuid


def _bt():
    import bittensor as bt  # imported lazily so the package works without bittensor
    return bt


class BittensorChain:
    def __init__(self, netuid: int, network: str = "finney", mechid: int = 0):
        bt = _bt()
        self.netuid, self.mechid = netuid, mechid
        self.client = bt.SyncClient(network)

    def _view(self, block: Optional[int]):
        if block is None:
            return self.client, False
        try:
            return self.client.at(block), False
        except Exception:  # noqa: BLE001  (older client / pruned node)
            return self.client, True

    def current_block(self) -> int:
        return int(self.client.block)

    def block_hash(self, block: int) -> str:
        return str(self.client.block_info(block).hash)

    def neurons(self, block: Optional[int] = None) -> list[Neuron]:
        view, _ = self._view(block)
        mg = view.subnets.metagraph(self.netuid)
        return [Neuron(uid=int(getattr(n, "uid", i)), hotkey=n.hotkey,
                       validator_permit=bool(getattr(n, "validator_permit", False)),
                       stake=float(getattr(n, "stake", 0) or 0)) for i, n in enumerate(mg.neurons)]

    def commitments(self, channel: int = 0, block: Optional[int] = None) -> list[CommitRecord]:
        bt = _bt()
        view, fallback = self._view(block)
        out = []
        for n in self.neurons(block):
            try:
                c = view.query(bt.storage.Commitments.ChannelCommitmentOf,
                               [self.mechid * _NETUID_STRIDE + self.netuid, n.hotkey, channel])
                rec = _to_record(n, c, channel) if c else None
            except Exception as ex:  # noqa: BLE001  one bad record must not hide the others
                # print(f"[chain] channel {channel} read failed for {n.hotkey[:12]}: {type(ex).__name__}: {ex}")
                continue
            if rec is None:
                continue
            if fallback and (rec.commit_block is None or rec.commit_block > block):
                continue
            out.append(rec)
        return sorted(out, key=lambda r: (r.commit_block if r.commit_block is not None else 1 << 62, r.hotkey))

    def commit(self, wallet, data: str, channel: int = 0) -> None:
        bt = _bt()
        self.client.execute(bt.SetChannelCommitment(self.netuid, mechid=self.mechid, channel=channel, data=data), wallet)

    def set_weights(self, wallet, uids, weights, version_key: int = 0) -> None:
        bt = _bt()
        self.client.execute(bt.SetWeights(self.netuid, uids=list(map(int, uids)),
                                          weights=list(map(float, weights)), mechid=self.mechid,
                                          version_key=version_key), wallet)


def _field_bytes(value) -> bytes:
    """A Raw*/BigRaw value as returned by the client: bytes, 0x-hex, or already-decoded text."""
    if isinstance(value, str):
        return bytes.fromhex(value[2:]) if value.startswith("0x") else value.encode()
    return bytes(value)


def _to_record(n: Neuron, c: dict, channel: int) -> Optional[CommitRecord]:
    """A ``ChannelCommitmentOf`` entry -> CommitRecord (None for non-raw or non-utf8 data)."""
    data = b"".join(_field_bytes(v) for f in c["info"]["fields"] for k, v in f.items()
                    if k.startswith("Raw") or k == "BigRaw")
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return None
    return CommitRecord(n.hotkey, n.uid, int(c["block"]), text, channel) if text else None
