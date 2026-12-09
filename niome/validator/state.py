"""Persistent validator state (JSON, atomic writes, bounded): first-seen blocks, king, epochs, attempts,
and the locked epoch extensions. Older state files (no ``extensions``, epochs without ``schedule``) load
as is: their epochs ran on the plain schedule, so the locked set starts empty."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class State:
    path: str
    first_seen: dict = field(default_factory=dict)     # "hotkey|commit_block" -> block
    king: Optional[dict] = None                         # {hotkey, model, epoch, score, first_seen_block, base}
    recent_kings: list = field(default_factory=list)    # [{hotkey, model, epoch}] newest last
    epochs: dict = field(default_factory=dict)          # str(epoch) -> {"weights": {hotkey: w}, ...}
    attempts: dict = field(default_factory=dict)        # str(epoch) -> failed attempts
    last_weights_block: int = 0
    followed_block: Optional[int] = None                # follower: block of the owner row last copied
    extensions: Optional[dict] = None                   # locked epoch extensions {"epoch": [extra_sub, extra_eval]}
    spent_payments: dict = field(default_factory=dict)  # fee payment "<block>-<idx>" -> {"epoch", "hotkey"}; never pruned

    @classmethod
    def load(cls, path: str) -> "State":
        if os.path.exists(path):
            with open(path) as fh:
                d = json.load(fh)
            known = set(cls.__dataclass_fields__) - {"path"}
            return cls(path=path, **{k: v for k, v in d.items() if k in known})
        return cls(path=path)

    def save(self):
        d = {k: v for k, v in self.__dict__.items() if k != "path"}
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(d, fh, indent=1, default=float)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def locked_extensions(self) -> Optional[dict]:
        """The extensions this validator has committed to; None only for a brand-new state (take config)."""
        if self.extensions is not None:
            return {int(k): (int(v[0]), int(v[1])) for k, v in self.extensions.items()}
        return {} if (self.epochs or self.king or self.first_seen) else None

    def observe(self, hotkey: str, commit_block: int) -> int:
        key = f"{hotkey}|{commit_block}"
        if key not in self.first_seen:
            self.first_seen[key] = int(commit_block)
        return self.first_seen[key]

    def spend(self, claims: dict, epoch: int):
        for ref, hk in claims.items():
            self.spent_payments[ref] = {"epoch": int(epoch), "hotkey": hk}

    def crown(self, king: dict, keep: int):
        self.king = king
        if not king.get("base") and not any(k["model"] == king["model"] for k in self.recent_kings):
            self.recent_kings.append({"hotkey": king["hotkey"], "model": king["model"], "epoch": king["epoch"],
                                      "digest": king.get("digest") or king["model"]})
            self.recent_kings = self.recent_kings[-keep:]

    def prune(self, keep_epochs: int, min_block: int):
        if len(self.epochs) > keep_epochs:
            for k in sorted(self.epochs, key=int)[:-keep_epochs]:
                del self.epochs[k]
        self.first_seen = {k: v for k, v in self.first_seen.items() if v >= min_block}
        if self.epochs:
            lo = min(map(int, self.epochs))
            self.attempts = {k: v for k, v in self.attempts.items() if int(k) >= lo - 1}
