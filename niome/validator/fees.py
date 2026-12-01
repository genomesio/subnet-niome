"""Submission fee (config.FeeSpec): an entrant of epoch e must reference a fee transfer made in e's window.

A payment ``<block>-<extrinsic index>`` counts for a hotkey's commitment when
  - block lies in e's submission window [close(e-1), close(e)) and is not after the commit block,
  - that extrinsic emitted Balances.Transfer event(s) to the fee address from the hotkey's owner coldkey
    (or the hotkey itself) totalling at least amount_rao,
  - no earlier-committed entrant of e already claimed the same payment.
Re-commits inside the window may keep referencing the same payment (only the latest commitment is read).
At close the window ends, so the payment cannot back any later epoch: one fee per evaluated entry.

Failing entries are marked ``unpaid`` / ``fee-reused`` and are never fetched or run. Chain read errors
raise, so the epoch attempt is retried rather than wrongly rejecting paid miners.
"""
from __future__ import annotations

from ..chain.base import Submission
from ..config import Config
from .king import Entry
from .schedule import Schedule


def check_fees(chain, cfg: Config, sched: Schedule, epoch: int, close_block: int,
               pairs: list[tuple[Entry, Submission]], log=print) -> None:
    fee = cfg.fee
    if not fee.required(epoch):
        return
    claimed: dict[str, str] = {}
    for e, sub in sorted(pairs, key=lambda p: (p[0].first_seen_block, p[0].hotkey)):
        ref = sub.payment_ref
        if ref is None:
            e.fail("unpaid", "commitment carries no fee payment reference")
            continue
        block, idx = ref
        if not sched.accepts(epoch, block) or block > e.first_seen_block:
            e.fail("unpaid", f"payment block {block} is outside epoch {epoch}'s submission window")
            continue
        if sub.payment in claimed:
            e.duplicate_of = claimed[sub.payment]
            e.fail("fee-reused", f"payment {sub.payment} already backs {claimed[sub.payment][:12]}")
            continue
        payers = {e.hotkey}
        owner = chain.owner_of(e.hotkey, close_block - 1)
        if owner:
            payers.add(owner)
        paid = sum(t.amount_rao for t in chain.transfers(block, idx)
                   if t.dest == fee.address and t.sender in payers)
        if paid < fee.amount_rao:
            e.fail("unpaid", f"payment {sub.payment}: {paid} rao from the hotkey's coldkey to the fee "
                             f"address, need {fee.amount_rao}")
            continue
        claimed[sub.payment] = e.hotkey
    n_ok = sum(1 for e, _ in pairs if e.status == "pending")
    log(f"[fees] epoch {epoch}: {n_ok}/{len(pairs)} entrants paid", flush=True)
