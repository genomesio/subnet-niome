"""Submission fee (config.FeeSpec): an evaluated entrant of epoch e must reference an unused fee payment.

A payment ``<block>-<extrinsic index>`` counts for a hotkey's commitment when
  - block is before e's close and not after the commit block (any earlier epoch is fine),
  - that extrinsic emitted Balances.Transfer event(s) to the fee address from the hotkey's owner coldkey
    (or the hotkey itself) totalling at least amount_rao,
  - it was not spent by an earlier evaluated epoch (state.spent_payments) and no earlier-committed
    entrant of e already claimed it in this epoch.
Legacy re-commits through the configured cutoff may reuse the same payment; only the selected commitment
is evaluated and claims the payment.

A payment is spent only when it backs an entry at an epoch's close (evaluation start): the claims returned
here are recorded by run_epoch once the epoch completes. A payment that backed nothing (no commitment, or
the commitment failed its checks) carries over to later epochs.

Failing entries are marked ``unpaid`` / ``fee-reused`` and are never fetched or run. Chain read errors
raise, so the epoch attempt is retried rather than wrongly rejecting paid miners.
"""
from __future__ import annotations

from ..chain.base import Submission
from ..config import Config
from .king import Entry
from .schedule import Schedule


def check_fees(chain, cfg: Config, sched: Schedule, epoch: int, close_block: int,
               pairs: list[tuple[Entry, Submission]], spent: dict | None = None, log=print) -> dict[str, str]:
    """Mark unpaid entries; return this epoch's claims {payment: hotkey}. ``spent``: payment -> {epoch, hotkey}
    of earlier epochs (a record for this same epoch, from an interrupted run, is ignored)."""
    fee = cfg.fee
    if not fee.required(epoch):
        return {}
    spent = spent or {}
    claimed: dict[str, str] = {}
    for e, sub in sorted(pairs, key=lambda p: (p[0].first_seen_block, p[0].hotkey)):
        ref = sub.payment_ref
        if ref is None:
            e.fail("unpaid", "commitment carries no fee payment reference")
            continue
        block, idx = ref
        if block >= close_block or block > e.first_seen_block:
            e.fail("unpaid", f"payment block {block} is after the commitment")
            continue
        prev = spent.get(sub.payment)
        if prev and int(prev.get("epoch", -1)) != epoch:
            e.duplicate_of = prev.get("hotkey")
            e.fail("fee-reused", f"payment {sub.payment} was already used in epoch {prev.get('epoch')}")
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
    log(f"[fees] epoch {epoch}: {len(claimed)}/{len(pairs)} entrants paid", flush=True)
    return claimed
