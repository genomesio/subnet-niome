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

First commitments are recovered by searching historical ``ChannelLastCommitment`` snapshots. The write
event and extrinsic at the first changed block provide the original payload, including multiple writes
within one block.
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

    def state_available(self, block: int) -> bool:
        return not self._view(block)[1]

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

    def commitments_in_window(self, channel: int, start_block: int, end_block: int,
                              first: bool = True) -> list[CommitRecord]:
        """Return the first or latest successful channel write per hotkey in a block range."""
        if start_block > end_block:
            return []

        bt = _bt()
        view_cache = {}

        def historical_view(block: int):
            if block not in view_cache:
                try:
                    view_cache[block] = self.client.at(block)
                except Exception as ex:  # noqa: BLE001
                    raise RuntimeError(f"historical state unavailable at block {block}") from ex
            return view_cache[block]

        end_view = historical_view(end_block)
        storage_key = bt.storage.Commitments.ChannelLastCommitment
        target = self.mechid * _NETUID_STRIDE + self.netuid
        mg = end_view.subnets.metagraph(self.netuid)
        neurons = [Neuron(uid=int(getattr(n, "uid", i)), hotkey=n.hotkey,
                          validator_permit=bool(getattr(n, "validator_permit", False)),
                          stake=float(getattr(n, "stake", 0) or 0)) for i, n in enumerate(mg.neurons)]

        if not first:
            commitment_key = bt.storage.Commitments.ChannelCommitmentOf
            out = []
            for neuron in neurons:
                key = [target, neuron.hotkey, channel]
                commit_block = _block_value(end_view.query(storage_key, key))
                if commit_block is None or not start_block <= commit_block <= end_block:
                    continue
                raw = end_view.query(commitment_key, key)
                rec = _to_record(neuron, raw, channel) if raw else None
                out.append(CommitRecord(neuron.hotkey, neuron.uid, commit_block,
                                        rec.plaintext if rec else None, channel))
            return sorted(out, key=lambda r: (r.commit_block, r.hotkey))

        start_view = historical_view(start_block - 1) if start_block > 0 else None
        first_blocks = {}
        for neuron in neurons:
            key = [target, neuron.hotkey, channel]
            latest = _block_value(end_view.query(storage_key, key))
            if latest is None or not start_block <= latest <= end_block:
                continue
            baseline = _block_value(start_view.query(storage_key, key)) if start_view is not None else None
            lo, hi = start_block, latest
            while lo < hi:
                mid = (lo + hi) // 2
                observed = _block_value(historical_view(mid).query(storage_key, key))
                if observed is not None and (baseline is None or observed > baseline):
                    hi = mid
                else:
                    lo = mid + 1
            observed = _block_value(historical_view(lo).query(storage_key, key))
            if observed is None or (baseline is not None and observed <= baseline):
                raise RuntimeError(f"could not locate first commitment for {neuron.hotkey} in block window")
            first_blocks[neuron.hotkey] = (neuron, lo)

        out = []
        for hotkey, (neuron, block) in first_blocks.items():
            extrinsic_idx, event_count = self._first_commitment_extrinsic(block, hotkey, channel)
            if event_count == 1:
                commitment = self._commitment_at_block(block, neuron, channel)
            else:
                commitment = self._commitment_from_extrinsic(block, extrinsic_idx, hotkey, channel)
            out.append(CommitRecord(hotkey, neuron.uid, block, commitment, channel))
        return sorted(out, key=lambda r: (r.commit_block, r.hotkey))

    def _first_commitment_extrinsic(self, block: int, hotkey: str, channel: int) -> tuple[int, int]:
        """Find the first channel-write extrinsic and count matching events in the block."""
        substrate = self.client._client._substrate
        events = self.client._call(substrate.events(self.block_hash(block)))
        indices = []
        for entry in events:
            rec = entry.value if hasattr(entry, "value") else entry
            if not isinstance(rec, dict):
                continue
            ev = rec.get("event", rec)
            if not isinstance(ev, dict) or ev.get("module_id") != "Commitments" \
                    or ev.get("event_id") != "CommitmentBurned":
                continue
            attrs = ev.get("attributes")
            if isinstance(attrs, dict):
                netuid, mechid = attrs.get("netuid"), attrs.get("mecid")
                ch, event_hotkey = attrs.get("channel"), attrs.get("hotkey")
            elif isinstance(attrs, (list, tuple)) and len(attrs) >= 4:
                netuid, mechid, ch, event_hotkey = attrs[:4]
            else:
                raise RuntimeError(f"malformed CommitmentBurned event at block {block}")
            try:
                if int(netuid) != self.netuid or int(mechid) != self.mechid or int(ch) != channel:
                    continue
                if _ss58(event_hotkey) == hotkey:
                    indices.append(int(rec["extrinsic_idx"]))
            except (KeyError, TypeError, ValueError) as ex:
                raise RuntimeError(f"malformed CommitmentBurned event at block {block}") from ex
        if not indices:
            raise RuntimeError(f"missing first-commit event for {hotkey} at block {block}")
        return min(indices), len(indices)

    def _commitment_at_block(self, block: int, neuron: Neuron, channel: int) -> Optional[str]:
        """Read a single-write block's payload from its historical storage snapshot."""
        bt = _bt()
        view = self.client.at(block)
        target = self.mechid * _NETUID_STRIDE + self.netuid
        raw = view.query(bt.storage.Commitments.ChannelCommitmentOf,
                         [target, neuron.hotkey, channel])
        try:
            record = _to_record(neuron, raw, channel) if raw else None
        except (KeyError, TypeError, ValueError):
            return None
        return record.plaintext if record else None

    def _commitment_from_extrinsic(self, block: int, extrinsic_idx: int, hotkey: str,
                                   channel: int) -> Optional[str]:
        """Decode the commitment payload from its first write extrinsic."""
        substrate = self.client._client._substrate
        block_data = self.client._call(substrate.get_block(block_hash=self.block_hash(block)))
        try:
            extrinsic = block_data["extrinsics"][extrinsic_idx]
            extrinsic = getattr(extrinsic, "value", extrinsic)
            for call in _calls_in(extrinsic.get("call")):
                if call.get("call_module") != "Commitments" \
                        or call.get("call_function") != "set_commitment_to":
                    continue
                args = _call_args(call)
                try:
                    matches = (_ss58(args["hotkey"]) == hotkey and int(args["netuid"]) == self.netuid
                               and int(args["mecid"]) == self.mechid and int(args["channel"]) == channel)
                except (KeyError, TypeError, ValueError):
                    continue
                if not matches:
                    continue
                data = b"".join(
                    _field_bytes(value)
                    for field in args["info"]["fields"]
                    for name, value in field.items()
                    if name.startswith("Raw") or name == "BigRaw"
                )
                return data.decode()
        except (IndexError, KeyError, TypeError, ValueError):
            return None
        return None


    def commit(self, wallet, data: str, channel: int = 0) -> None:
        bt = _bt()
        self.client.execute(bt.SetChannelCommitment(self.netuid, mechid=self.mechid, channel=channel, data=data), wallet)

    def set_weights(self, wallet, uids, weights, version_key: int = 0) -> None:
        bt = _bt()
        self.client.execute(bt.SetWeights(self.netuid, uids=list(map(int, uids)),
                                          weights=list(map(float, weights)), mechid=self.mechid,
                                          version_key=version_key), wallet)


    def _uid_index(self, hotkey: str, block: Optional[int]):
        from bittensor.settings import GLOBAL_MAX_SUBNET_COUNT
        uid = next((n.uid for n in self.neurons(block) if n.hotkey == hotkey), None)
        return uid, self.mechid * GLOBAL_MAX_SUBNET_COUNT + self.netuid

    def weights_of(self, hotkey: str, block: Optional[int] = None) -> dict[int, float]:
        """The weight row ``hotkey`` has on chain as of ``block`` (head if None), normalised to sum 1;
        {} if the hotkey is not registered or has no row."""
        bt = _bt()
        uid, idx = self._uid_index(hotkey, block)
        if uid is None:
            return {}
        view, _ = self._view(block)
        row = view.query(bt.storage.SubtensorModule.Weights, [idx, uid]) or []
        total = sum(int(v) for _, v in row)
        return {int(t): int(v) / total for t, v in row} if total else {}

    def last_weights_block(self, hotkey: str, block: Optional[int] = None) -> Optional[int]:
        """Block at which ``hotkey`` last set (or, on commit-reveal subnets, committed) weights."""
        bt = _bt()
        uid, idx = self._uid_index(hotkey, block)
        if uid is None:
            return None
        view, _ = self._view(block)
        last = view.query(bt.storage.SubtensorModule.LastUpdate, [idx]) or []
        return int(last[uid]) if uid < len(last) and int(last[uid]) > 0 else None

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


def _block_value(value) -> Optional[int]:
    value = getattr(value, "value", value)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as ex:
        raise RuntimeError(f"invalid ChannelLastCommitment value: {value!r}") from ex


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


def _unwrap(value):
    while not isinstance(value, dict) and hasattr(value, "value"):
        value = value.value
    return value


def _calls_in(value):
    """Yield decoded calls in dispatch order, including Proxy and Utility child calls."""
    value = _unwrap(value)
    if isinstance(value, dict):
        if "call_module" in value and "call_function" in value:
            yield value
            for arg in value.get("call_args", []):
                if isinstance(arg, dict):
                    yield from _calls_in(arg.get("value"))
            return
        for child in value.values():
            yield from _calls_in(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _calls_in(child)


def _call_args(call: dict) -> dict:
    args = {}
    for arg in call["call_args"]:
        args[arg["name"]] = _unwrap(arg["value"])
    return args


def _to_record(n: Neuron, c: dict, channel: int) -> Optional[CommitRecord]:
    """A ``ChannelCommitmentOf`` entry -> CommitRecord (None for non-raw or non-utf8 data)."""
    data = b"".join(_field_bytes(v) for f in c["info"]["fields"] for k, v in f.items()
                    if k.startswith("Raw") or k == "BigRaw")
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return None
    return CommitRecord(n.hotkey, n.uid, int(c["block"]), text, channel) if text else None
