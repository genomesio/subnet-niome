"""King-of-the-hill decision and weights (keyed by hotkey, mapped to uids only when setting weights)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..components.base import TaskComponent, paired_bootstrap
from ..config import EpochSpec

BASE_HOTKEY = "base:deepvariant-1.10.0-wgs"


@dataclass
class Entry:
    hotkey: str
    uid: Optional[int]
    model_hash: str                          # committed: sha256 of the .dvw
    first_seen_block: int
    npz_path: str = ""                       # private decrypted weights (0600), deleted after the epoch
    digest: str = ""                         # canonical tensor digest (dedupe identity; verifies a king's npz)
    sketch: Any = None                       # delta-from-base sketch (copy detection)
    delta: dict = field(default_factory=dict)
    counts: Optional[np.ndarray] = None      # (units, ...) from the task component; axis 0 is resampled
    valid: bool = False
    status: str = "pending"                  # public, coarse: ok fetch hash decrypt no-key invalid run empty
                                             # duplicate near-copy base-copy copy-output unpaid fee-reused
    error: str = ""                          # private detail, never published
    output_hash: str = ""
    score: float = 0.0
    duplicate_of: str = ""
    url: str = ""
    commitment: str = ""
    is_king: bool = False                    # the defending king (incumbent bundle)
    is_base: bool = False                    # stock DeepVariant reference

    def fail(self, status: str, error: str = ""):
        self.valid, self.status, self.error = False, status, error or status
        return self

    def rank_key(self):
        # ties: the defending king first, then earliest seen
        return (-self.score, not self.is_king, self.first_seen_block, self.hotkey)


@dataclass
class Decision:
    king: Optional[Entry]
    dethroned: bool
    challenger: Optional[Entry]
    stats: dict = field(default_factory=dict)
    ranking: list = field(default_factory=list)


def priority(e: Entry):
    """Who keeps a contested model: the defending king always, then base, then earliest first-seen."""
    return (not e.is_king, not e.is_base, e.first_seen_block, e.hotkey)


def dedupe(entries: list[Entry]) -> list[Entry]:
    """Identical model hashes or identical outputs: only the highest-priority entry counts. Only
    verified entries can claim priority, so committing someone else's hash with a junk envelope
    cannot knock out the real model."""
    by_digest, by_output = {}, {}
    for e in sorted(entries, key=priority):
        if not e.valid:
            continue
        ident = e.digest or e.model_hash         # same weights in a different .dvw are still a duplicate
        if ident in by_digest:
            e.duplicate_of = by_digest[ident].hotkey
            e.fail("duplicate", "duplicate model weights")
            continue
        by_digest[ident] = e
        if e.output_hash:
            if e.output_hash in by_output:
                e.duplicate_of = by_output[e.output_hash].hotkey
                e.fail("copy-output", "calls identical to a defending or earlier model")
                continue
            by_output[e.output_hash] = e
    return entries


def decide(entries: list[Entry], king: Entry, spec: EpochSpec, comp: TaskComponent, params: dict,
           rng: np.random.Generator) -> Decision:
    """The defending king (base DeepVariant at genesis) is re-evaluated on the same task. The best
    valid challenger takes the crown iff diff >= margin and the paired-bootstrap lower bound > 0
    (units of the task component's counts, axis 0, resampled jointly)."""
    for e in entries:
        e.score = comp.score(e.counts.sum(0), params)[0] if e.valid and e.counts is not None else 0.0
    valid = sorted([e for e in entries if e.valid], key=Entry.rank_key)
    challengers = [e for e in valid if e is not king and not e.is_base]
    if not (king.valid and king.counts is not None):
        new = challengers[0] if challengers else None
        return Decision(new, new is not None, new, {"reason": "king invalid on this task"}, valid)
    if not challengers:
        return Decision(king, False, None, {"reason": "no valid challenger"}, valid)
    best = challengers[0]
    obs, lo, hi, p = paired_bootstrap(best.counts, king.counts, spec.bootstrap_reps, rng,
                                      lambda t: comp.score_batch(t, params), spec.bootstrap_alpha,
                                      score=lambda t: comp.score(t, params)[0])
    win = obs >= spec.margin and lo > 0
    stats = {"diff": obs, "ci_lo": lo, "ci_hi": hi, "p_not_better": p, "margin": spec.margin}
    return Decision(best if win else king, win, best, stats, valid)


def hotkey_weights(dec: Decision, base: Optional[Entry], spec: EpochSpec, owner_hotkey: str) -> dict[str, float]:
    """King gets king_share (everything is burned to the owner while the king is base DeepVariant).
    Runners-up must beat base DeepVariant on this task to be paid; they split the rest with geometric
    decay. Unassigned mass is burned to the owner hotkey."""
    w: dict[str, float] = {}

    def add(hk, x):
        w[hk] = w.get(hk, 0.0) + x

    king = dec.king
    if king is None or king.is_base or king.hotkey == BASE_HOTKEY:
        add(owner_hotkey, 1.0)
        return w
    add(king.hotkey, spec.king_share)
    floor = base.score if base is not None and base.valid else 0.0
    rest = [e for e in dec.ranking if e is not king and not e.is_base and e.hotkey != king.hotkey
            and e.score > floor][:spec.max_runners_up]
    if rest and spec.king_share < 1:
        r = spec.runner_up_decay ** np.arange(len(rest))
        r = r / r.sum() * (1 - spec.king_share)
        for e, x in zip(rest, r):
            add(e.hotkey, float(x))
    else:
        add(owner_hotkey, 1 - spec.king_share)
    return {k: v for k, v in w.items() if v > 0}


def to_uid_vector(hk_weights: dict[str, float], neurons, owner_uid: int) -> tuple[list[int], list[float]]:
    """Map hotkey weights onto the current metagraph; mass of deregistered hotkeys (or of a hotkey
    whose uid was re-registered by someone else) goes to the owner uid."""
    uid_of = {n.hotkey: n.uid for n in neurons}
    out: dict[int, float] = {}
    for hk, x in hk_weights.items():
        u = uid_of.get(hk, owner_uid)
        out[u] = out.get(u, 0.0) + x
    if not out or sum(out.values()) <= 0:
        out = {owner_uid: 1.0}
    tot = sum(out.values())
    uids = sorted(out)
    return uids, [out[u] / tot for u in uids]
