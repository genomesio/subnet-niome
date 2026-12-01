"""Bittensor v11 (intent API) adapter.

Head reads (metagraph, block hash, channel commitments) were exercised against finney in v2. Reads at a
past block go through ``SyncClient.at(block)`` (a snapshot pinned to that block); if the snapshot API is
unavailable the adapter falls back to head reads and keeps only commitments whose block is <= the
requested block. At-block reads and writes (SetChannelCommitment, SetWeights) follow the v11 API but
have not been executed against a live chain.

Channel commitments are read from storage, not through the ``channel_commitment`` read: bittensor 11.3.7
raises ValueError on records over 128 bytes (``BigRaw``, returned as text rather than hex), which every
<COMMIT_PREFIX> commitment is.

Fee checks read one block's ``System.Events`` (the payment's block, named in the commitment) and keep the
Balances.Transfer events of the named extrinsic. The sync client has no public events read in 11.3.7, so
it goes through the client's substrate transport.
"""
from __future__ import annotations

from typing import Optional

from .base import CommitRecord, Neuron, TransferRecord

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


    def transfers(self, block: int, extrinsic_idx: int) -> list[TransferRecord]:
        h = self.block_hash(block)
        events = self.client._call(self.client._client._substrate.events(h))
        out = []
        for entry in events:
            rec = entry.value if hasattr(entry, "value") else entry
            if not isinstance(rec, dict):
                continue
            ev = rec.get("event", rec)
            if not isinstance(ev, dict) or ev.get("module_id") != "Balances" or ev.get("event_id") != "Transfer":
                continue
            try:
                if int(rec.get("extrinsic_idx")) != extrinsic_idx:
                    continue
            except (TypeError, ValueError):
                continue
            at = ev.get("attributes")
            if isinstance(at, dict):
                frm, to, amt = at.get("from"), at.get("to"), at.get("amount")
            elif isinstance(at, (list, tuple)) and len(at) == 3:
                frm, to, amt = at
            else:
                continue
            try:
                out.append(TransferRecord(block, extrinsic_idx, _ss58(frm), _ss58(to), int(amt)))
            except (TypeError, ValueError):
                continue
        return out

    def owner_of(self, hotkey: str, block: Optional[int] = None) -> Optional[str]:
        bt = _bt()
        view, _ = self._view(block)
        try:
            v = view.query(bt.storage.SubtensorModule.Owner, [hotkey])
        except Exception:  # noqa: BLE001
            return None
        v = getattr(v, "value", v)
        return _ss58(v) if v else None

    def transfer(self, wallet, dest: str, amount_rao: int) -> str:
        bt = _bt()
        res = self.client.execute(bt.Transfer(dest_ss58=dest, amount_tao=bt.Balance.from_rao(int(amount_rao))),
                                  wallet)
        if not getattr(res, "success", False) or not getattr(res, "extrinsic_id", None):
            raise RuntimeError(f"transfer failed: {getattr(res, 'message', res)}")
        return str(res.extrinsic_id)


def _ss58(v) -> str:
    """An AccountId as decoded by the client (ss58 text, 0x-hex, or raw 32 bytes / int list) -> ss58."""
    if isinstance(v, str) and not v.startswith("0x"):
        return v
    from bittensor.sp_core import ss58_encode
    if isinstance(v, str):
        raw = bytes.fromhex(v[2:])
    elif isinstance(v, (list, tuple)) and len(v) == 1:
        return _ss58(v[0])
    else:
        raw = bytes(v)
    if len(raw) != 32:
        raise ValueError("not an account id")
    return ss58_encode(raw, 42)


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
