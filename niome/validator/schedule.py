"""Epoch arithmetic. All validators derive the same windows from chain block numbers.

    epoch e:   [start(e), start(e) + epoch_blocks)
    close(e) = start(e) + submission_close_offset   commitments at/after close roll to e+1
    seed(e)  = close(e) + seed_delay_blocks         hash of this block seeds the hidden task
"""
from __future__ import annotations

from ..config import EpochSpec


class Schedule:
    def __init__(self, spec: EpochSpec):
        self.s = spec

    def epoch_of(self, block: int) -> int:
        return max(0, (block - self.s.genesis_block) // self.s.epoch_blocks)

    def start(self, e: int) -> int:
        return self.s.genesis_block + e * self.s.epoch_blocks

    def close(self, e: int) -> int:
        return self.start(e) + self.s.submission_close_offset

    def seed_block(self, e: int) -> int:
        return self.close(e) + self.s.seed_delay_blocks

    def submission_epoch(self, commit_block: int) -> int:
        """Epoch a commitment published at commit_block competes in."""
        e = self.epoch_of(commit_block)
        return e if commit_block < self.close(e) else e + 1

    def accepts(self, e: int, commit_block: int) -> bool:
        return self.submission_epoch(commit_block) == e

    def seconds_until(self, current_block: int, target_block: int) -> float:
        return max(0, target_block - current_block) * self.s.block_time_s
