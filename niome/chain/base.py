"""Chain abstraction + the on-chain formats (private fine-tuned DeepVariant weights).

A miner submits by publishing a plain channel-0 commitment:

    <COMMIT_PREFIX>|<epoch>|<model hash>|<envelope sha256>|<envelope url>[|<payment block>-<extrinsic index>]

The model hash is the sha256 of the .dvw file; the
.dvw itself travels in an envelope encrypted to the validators' advertised X25519 keys. The optional
payment reference names the submission-fee transfer (see config.FeeSpec); it is required once fees apply.

Every read takes ``block``: validators read commitments and neurons as of the epoch's close block, so
all of them see the same set regardless of when they poll.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from ..config import CHANNEL_PERIODIC, COMMIT_PREFIX, MAX_COMMIT_BYTES

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DIGITS = re.compile(r"^[0-9]{1,12}$")
URL_RE = re.compile(r"^(https?|file)://[\x21-\x7e]{1,400}$")
PAYMENT_RE = re.compile(r"^[0-9]{1,12}-[0-9]{1,6}$")


class CommitmentError(ValueError):
    pass


def _epoch(s: str) -> int:
    if not isinstance(s, str) or not DIGITS.match(s):
        raise CommitmentError("bad epoch")
    return int(s)


@dataclass(frozen=True)
class Submission:
    epoch: int
    model_hash: str      # sha256 of the .dvw file
    envelope_hash: str   # sha256 of the encrypted envelope bytes
    url: str
    payment: Optional[str] = None   # "<block>-<extrinsic index>" of the fee transfer
    track: str = "p"

    def __post_init__(self):
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int) or not 0 <= self.epoch < 10**12:
            raise CommitmentError("bad epoch")
        if not isinstance(self.model_hash, str) or not HEX64.match(self.model_hash) \
                or not isinstance(self.envelope_hash, str) or not HEX64.match(self.envelope_hash):
            raise CommitmentError("hashes must be 64 lowercase hex chars")
        if not isinstance(self.url, str) or "|" in self.url or not URL_RE.match(self.url):
            raise CommitmentError("bad envelope url")
        if self.payment is not None and (not isinstance(self.payment, str) or not PAYMENT_RE.match(self.payment)):
            raise CommitmentError("bad payment reference (want <block>-<extrinsic index>)")

    @property
    def payment_ref(self) -> Optional[tuple[int, int]]:
        if self.payment is None:
            return None
        b, i = self.payment.split("-")
        return int(b), int(i)

    @property
    def channel(self) -> int:
        return CHANNEL_PERIODIC

    def encode(self) -> str:
        s = f"{COMMIT_PREFIX}|{self.epoch}|{self.model_hash}|{self.envelope_hash}|{self.url}"
        if self.payment is not None:
            s += f"|{self.payment}"
        if len(s.encode()) > MAX_COMMIT_BYTES:
            raise CommitmentError(f"commitment exceeds {MAX_COMMIT_BYTES} bytes")
        return s

    @classmethod
    def decode(cls, s) -> "Submission":
        if not isinstance(s, str) or not s or len(s.encode("utf-8", "replace")) > MAX_COMMIT_BYTES:
            raise CommitmentError("empty or oversized commitment")
        parts = s.strip().split("|")
        if len(parts) not in (5, 6) or parts[0] != COMMIT_PREFIX:
            raise CommitmentError("bad prefix/arity")
        return cls(_epoch(parts[1]), parts[2], parts[3], parts[4], parts[5] if len(parts) == 6 else None)


@dataclass
class CommitRecord:
    hotkey: str
    uid: Optional[int]
    commit_block: Optional[int]   # block the commitment was published at (chain-reported; None = unknown)
    plaintext: Optional[str]
    channel: int = 0


@dataclass(frozen=True)
class TransferRecord:
    """One Balances.Transfer event emitted by extrinsic ``extrinsic_idx`` of ``block``."""
    block: int
    extrinsic_idx: int
    sender: str
    dest: str
    amount_rao: int


@dataclass
class Neuron:
    uid: int
    hotkey: str
    validator_permit: bool = False
    stake: float = 0.0


@dataclass
class ChainState:
    block: int
    neurons: list[Neuron] = field(default_factory=list)


class Chain(Protocol):
    netuid: int

    def current_block(self) -> int: ...
    def block_hash(self, block: int) -> str: ...
    def neurons(self, block: Optional[int] = None) -> list[Neuron]: ...
    def state_available(self, block: int) -> bool: ...   # historical state readable at block (not pruned)
    def commitments(self, channel: int = 0, block: Optional[int] = None) -> list[CommitRecord]: ...
    def commitments_in_window(self, channel: int, start_block: int,
                              end_block: int, first: bool = True) -> list[CommitRecord]: ...
    def commit(self, wallet, data: str, channel: int = 0) -> None: ...
    def set_weights(self, wallet, uids: list[int], weights: list[float], version_key: int = 0) -> None: ...
    def weights_of(self, hotkey: str, block: Optional[int] = None) -> dict[int, float]: ...
    def last_weights_block(self, hotkey: str, block: Optional[int] = None) -> Optional[int]: ...
    def transfers(self, block: int, extrinsic_idx: int) -> list[TransferRecord]: ...
    def owner_of(self, hotkey: str, block: Optional[int] = None) -> Optional[str]: ...
    def transfer(self, wallet, dest: str, amount_rao: int) -> str: ...   # returns "<block>-<index>"
