"""Epoch arithmetic. All validators derive the same windows from chain block numbers.

    epoch e:   [start(e), end(e))                     end(e) = start(e) + epoch_blocks + sub(e) + ev(e)
    close(e) = start(e) + submission_close_offset + sub(e)   commitments at/after close roll to e+1
    seed(e)  = close(e) + seed_delay_blocks                  hash of this block seeds the hidden task
    start(e) = genesis + e * epoch_blocks + sum over k < e of (sub(k) + ev(k))

sub(e) / ev(e) are the per-epoch extensions (EpochSpec.extensions): extra submission and extra
evaluation blocks for epoch e, 0 for every epoch without one. Extending epoch e never moves an earlier
epoch, so already-evaluated epochs keep their windows.

Extensions are added while the chain runs, so a validator locks the set it has accepted into its state
(``adopt``): a new or changed extension is taken only if it moves no boundary at or before the current
block. That keeps a late or mistyped config edit from rewriting an epoch that is already closed.
"""
from __future__ import annotations

import bisect
from typing import Iterable, Optional, Union

from ..config import EpochSpec

Extensions = dict[int, tuple[int, int]]
BOUNDS = ("start", "close", "seed_block", "end")


def parse_extensions(raw: Union[None, dict, Iterable]) -> Extensions:
    """[(epoch, extra_sub, extra_eval), ...] (config) or {"epoch": [extra_sub, extra_eval]} (state.json)."""
    out: Extensions = {}
    if not raw:
        return out
    items = ([(k, *v) for k, v in raw.items()] if isinstance(raw, dict) else [tuple(x) for x in raw])
    for it in items:
        if len(it) != 3:
            raise ValueError(f"epoch extension {it!r}: expected (epoch, extra_submission_blocks, extra_eval_blocks)")
        e, sub, ev = (int(x) for x in it)
        if e < 0 or sub < 0 or ev < 0:
            raise ValueError(f"epoch extension {it!r}: values must be >= 0")
        if e in out:
            raise ValueError(f"epoch extension for epoch {e} given twice")
        if sub or ev:
            out[e] = (sub, ev)
    return out


def dump_extensions(ext: Extensions) -> dict:
    return {str(e): [s, v] for e, (s, v) in sorted(ext.items())}


class Schedule:
    def __init__(self, spec: EpochSpec, extensions: Union[None, dict, Iterable] = None):
        """extensions: None = take them from spec; otherwise the (locked) set to use."""
        self.s = spec
        self.ext = parse_extensions(spec.extensions if extensions is None else extensions)
        self._eps = sorted(self.ext)
        self._cum = [0]                      # _cum[i] = total extension of epochs _eps[:i]
        for e in self._eps:
            self._cum.append(self._cum[-1] + sum(self.ext[e]))

    def extra(self, e: int) -> tuple[int, int]:
        return self.ext.get(e, (0, 0))

    def start(self, e: int) -> int:
        return self.s.genesis_block + e * self.s.epoch_blocks + self._cum[bisect.bisect_left(self._eps, e)]

    def end(self, e: int) -> int:
        return self.start(e) + self.blocks(e)

    def blocks(self, e: int) -> int:
        return self.s.epoch_blocks + sum(self.extra(e))

    def close(self, e: int) -> int:
        return self.start(e) + self.s.submission_close_offset + self.extra(e)[0]

    def seed_block(self, e: int) -> int:
        return self.close(e) + self.s.seed_delay_blocks

    def epoch_of(self, block: int) -> int:
        if block < self.s.genesis_block:
            return 0
        hi = (block - self.s.genesis_block) // self.s.epoch_blocks   # extensions only push starts later
        return max(0, bisect.bisect_right(range(hi + 1), block, key=self.start) - 1)

    def submission_epoch(self, commit_block: int) -> int:
        """Epoch a commitment published at commit_block competes in."""
        e = self.epoch_of(commit_block)
        return e if commit_block < self.close(e) else e + 1

    def accepts(self, e: int, commit_block: int) -> bool:
        return self.submission_epoch(commit_block) == e

    def seconds_until(self, current_block: int, target_block: int) -> float:
        return max(0, target_block - current_block) * self.s.block_time_s

    def info(self, e: int) -> dict:
        """Everything about epoch e's window, as recorded in state.json and the published files."""
        sub, ev = self.extra(e)
        return {"epoch": e, "start_block": self.start(e), "close_block": self.close(e),
                "seed_block": self.seed_block(e), "end_block": self.end(e), "epoch_blocks": self.blocks(e),
                "extra_submission_blocks": sub, "extra_eval_blocks": ev}

    def doc(self, block: int) -> dict:
        """<public>/schedule.json: parameters, locked extensions, and the current/next windows."""
        e = self.epoch_of(block)
        return {"genesis_block": self.s.genesis_block, "epoch_blocks": self.s.epoch_blocks,
                "submission_close_offset": self.s.submission_close_offset,
                "recommit_until_block": self.s.recommit_until_block,
                "seed_delay_blocks": self.s.seed_delay_blocks, "block_time_s": self.s.block_time_s,
                "extensions": [[k, *v] for k, v in sorted(self.ext.items())], "block": block,
                "submission_epoch": self.submission_epoch(block), "current": self.info(e),
                "next": self.info(e + 1)}

    # -- locking ---------------------------------------------------------------
    def moved_past(self, other: "Schedule", block: int) -> Optional[str]:
        """First boundary that differs between self and other and lies at/before ``block`` in either."""
        hi = max(self.epoch_of(block), other.epoch_of(block)) + 1
        for e in range(hi + 1):
            for name in BOUNDS:
                a, b = getattr(self, name)(e), getattr(other, name)(e)
                if a != b and min(a, b) <= block:
                    return f"epoch {e} {name.replace('_block', '')} {a} -> {b} (block {block})"
        return None


def adopt(spec: EpochSpec, locked: Optional[Extensions], block: int, log=print) -> Extensions:
    """Merge the configured extensions into the locked set, one epoch at a time (ascending). A change is
    taken only if it moves no boundary at or before ``block``; otherwise the locked value stays.
    locked=None (no history at all) takes the config as is."""
    want = parse_extensions(spec.extensions)
    if locked is None:
        return want
    cur = dict(locked)
    for e in sorted(set(want) | set(cur)):
        w, h = want.get(e, (0, 0)), cur.get(e, (0, 0))
        if w == h:
            continue
        cand = {k: v for k, v in cur.items() if k != e}
        if w != (0, 0):
            cand[e] = w
        why = Schedule(spec, cur).moved_past(Schedule(spec, cand), block)
        if why:
            _warn_once(log, (e, w, h), f"[schedule] extension for epoch {e} {list(w)} not applied (kept {list(h)}): "
                            f"it would move a passed boundary: {why}")
            continue
        log(f"[schedule] extension for epoch {e}: {list(h)} -> {list(w)} "
            f"(extra submission, extra eval blocks)", flush=True)
        cur = cand
    return cur


_warned: set = set()


def _warn_once(log, key, msg: str):
    if key not in _warned:
        _warned.add(key)
        log(msg, flush=True)
