"""One periodic epoch (2-3 days): close -> intake -> task -> evaluate (king, base, challengers) -> decide -> publish.

Commitments and neurons are read as of the close block, so every validator sees the same entrants.
The genesis king is stock DeepVariant (owned by the owner hotkey: its share is burned). The defending
king re-runs from its own published .dvw; a king that also resubmits competes as a normal challenger.
"""
from __future__ import annotations

import contextlib
import os
import shutil
from typing import Optional

from ..config import PROTOCOL_VERSION, Config
from ..dv import bundle as B
from ..dv.runtime import DVRuntime
from ..privacy.envelope import ValidatorKey
from ..seeding import rng, task_seed
from ..tasks.source import get_task
from .evaluate import components, score_entries
from .fees import check_fees
from .intake import copy_checks, open_submission, submissions
from .king import BASE_HOTKEY, Entry, decide, dedupe, hotkey_weights
from .publish import (leaderboard, load_published_king, publish_board, publish_king, publish_payments,
                      publish_submissions, submissions_doc)
from .schedule import Schedule
from .state import State


class NotReady(Exception):
    pass


def owner_hotkey(chain, cfg: Config, block: Optional[int] = None) -> str:
    return next((n.hotkey for n in chain.neurons(block) if n.uid == cfg.epoch.owner_uid), "owner")


def run_epoch(chain, cfg: Config, state: State, epoch: int, workdir: str, key: ValidatorKey, me: str,
              public_dir: str, base: dict, rt: DVRuntime, allow_file: bool = False, log=print) -> dict:
    sched = Schedule(cfg.epoch, state.locked_extensions())
    window = sched.info(epoch)
    close, sb = sched.close(epoch), sched.seed_block(epoch)
    if chain.current_block() < sb:
        raise NotReady(f"seed block {sb} not produced yet")
    ep_dir = os.path.join(workdir, f"epoch_{epoch}")
    priv = os.path.join(ep_dir, "private")
    os.makedirs(priv, mode=0o700, exist_ok=True)
    base_sketch = B.delta_sketch(base, base)

    # 1. entrants as of close, published (hotkeys + hashes only) before scoring
    submission_start = sched.start(epoch) if epoch == 0 else sched.close(epoch - 1)
    pairs = submissions(chain, epoch, submission_start, close, cfg.epoch.recommit_until_block,
                        lambda b: sched.accepts(epoch, b), state, log)
    log(f"[epoch {epoch}] {len(pairs)} submissions: "
          + ", ".join(f"{e.hotkey[:12]}:{e.model_hash[:12]}" for e, _ in pairs), flush=True)
    
    paid = check_fees(chain, cfg, sched, epoch, close, pairs, state.spent_payments, log)   # unpaid: never fetched
    entries = [open_submission(e, s, key, me, priv, base, base_sketch, allow_file)
               if e.status == "pending" else e for e, s in pairs]
    publish_submissions(public_dir, submissions_doc(epoch, close, entries, window))

    # 2. defenders: base DeepVariant always; the reigning king from its published bundle
    owner = owner_hotkey(chain, cfg, close)
    base_e = Entry(BASE_HOTKEY, None, B.SPEC["base_digest"], -1, valid=True, status="ok", is_base=True,
                   digest=B.SPEC["base_digest"])
    king_e = base_e
    k = state.king
    if k and not k.get("base"):
        m = load_published_king(public_dir, k["model"], base, k.get("digest"))
        king_e = Entry(k["hotkey"], None, k["model"], k.get("first_seen_block", -1), is_king=True,
                       commitment=k.get("commitment", ""))
        if m is None:
            king_e.fail("missing", "published king bundle missing or corrupt")
        else:
            king_e.npz_path = m.save_npz(os.path.join(priv, "king.npz"))
            king_e.digest = m.sha256
            king_e.sketch, king_e.valid, king_e.status = B.delta_sketch(m.weights, base), True, "ok"
            del m
    else:
        base_e.is_king = True
    uid_of = {n.hotkey: n.uid for n in chain.neurons(close)}
    if king_e is not base_e:
        king_e.uid = uid_of.get(king_e.hotkey)
        if king_e.uid is None:
            king_e.fail("deregistered", "king hotkey no longer registered")
    entries = [base_e] + ([king_e] if king_e is not base_e else []) + entries

    # 3. copy checks before spending DeepVariant time
    recent = []
    for r in state.recent_kings:
        if r["model"] == king_e.model_hash:
            continue
        m = load_published_king(public_dir, r["model"], base, r.get("digest"))
        if m is not None:
            recent.append((r["hotkey"], m.sha256, B.delta_sketch(m.weights, base)))
            del m
    copy_checks(entries, king_e, recent, cfg)
    dedupe(entries)

    # 4. task (built by the configured task component from the block seed) and evaluation
    comp, params = cfg.task_component()
    seed = task_seed(chain.block_hash(sb), epoch, PROTOCOL_VERSION)
    task_dir = os.path.join(ep_dir, "task")
    src = get_task(chain, cfg, epoch, seed, close, task_dir, key, me, allow_file, log)
    score_entries(entries, task_dir, os.path.join(ep_dir, "runs"), cfg, rt, f"epoch_{epoch}", log)
    dedupe(entries)                       # identical outputs (king and base keep priority)
    dec = decide(entries, king_e, cfg.epoch, comp, params, rng(seed, "bootstrap"))
    log(f"[epoch {epoch}] decision: dethroned={dec.dethroned} king={dec.king.hotkey[:16]} "
            f"score={dec.king.score:.4f} challenger={dec.challenger.hotkey[:16] if dec.challenger else None} "
            f"score={dec.challenger.score:.4f}" if dec.challenger else "", flush=True)
    if dec.king is None:                  # king invalid and no valid challenger: base reclaims
        dec.king = base_e

    # 5. crown, publish (only the king's weights), weights by hotkey
    block = chain.current_block()
    newk = dec.king
    if newk.is_base:
        state.crown({"hotkey": BASE_HOTKEY, "model": base_e.model_hash, "epoch": epoch, "base": True,
                     "score": base_e.score, "first_seen_block": -1}, cfg.epoch.recent_kings)
    else:
        publish_king(public_dir, epoch, newk, block)
        state.crown({"hotkey": newk.hotkey, "model": newk.model_hash, "digest": newk.digest or newk.model_hash,
                     "epoch": epoch, "score": newk.score,
                     "first_seen_block": newk.first_seen_block, "commitment": newk.commitment,
                     "crowned_epoch": epoch if dec.dethroned else (k or {}).get("crowned_epoch", epoch)},
                    cfg.epoch.recent_kings)
    hw = hotkey_weights(dec, base_e, cfg.epoch, owner)
    comps = {id(e): components(e, comp, params) for e in entries}
    for e in entries:
        if e.uid is None and not e.is_base:
            e.uid = uid_of.get(e.hotkey)
    summary = {
        "protocol": PROTOCOL_VERSION, "epoch": epoch, "close_block": close, "seed_block": sb, "schedule": window,
        "task": src,
        "dethroned": dec.dethroned, "king": state.king, "decision": dec.stats,
        "base_score_pct": round(100 * base_e.score, 2) if base_e.valid else None,
        "leaderboard": leaderboard(entries, newk, base_e, comps),
        "weights": {hk: round(float(x), 6) for hk, x in hw.items()},
        "payments_used": paid,
    }
    if src.get("source") == "local":
        summary["task_seed"] = seed
    publish_board(public_dir, epoch, summary)
    state.epochs[str(epoch)] = {"weights": summary["weights"], "king": state.king, "dethroned": dec.dethroned,
                                "schedule": window}
    state.attempts.pop(str(epoch), None)
    state.spend(paid, epoch)                     # fee payments that backed an entry are used up
    publish_payments(public_dir, state.spent_payments)
    state.prune(cfg.epoch.keep_epochs, sched.start(max(0, epoch - cfg.epoch.keep_epochs)))
    state.save()

    # 6. private material never outlives the epoch; the task's public part is kept for audit (its truth is
    #    re-derived from the published seed)
    shutil.rmtree(priv, ignore_errors=True)
    shutil.rmtree(os.path.join(task_dir, "private"), ignore_errors=True)
    with contextlib.suppress(FileNotFoundError):  # a task without its truth must never be reused (tasks/source.py)
        os.remove(os.path.join(task_dir, "source.json"))
    shutil.rmtree(os.path.join(ep_dir, "runs"), ignore_errors=True)
    shutil.rmtree(rt.host(f"tasks/epoch_{epoch}"), ignore_errors=True)
    log(f"[epoch {epoch}] king {newk.hotkey[:16]} score {newk.score:.4f} dethroned={dec.dethroned}", flush=True)
    return summary


def latest_weights(state: State) -> dict[str, float]:
    if not state.epochs:
        return {}
    return state.epochs[max(state.epochs, key=int)]["weights"]
