"""Public output of a validator.

    <public>/submissions/epoch_<e>.json   who submitted for epoch e: hotkey, uid, commit block, model hash,
                                          URL, intake status (written right after close, before scoring)
    <public>/periodic/epoch_<e>.json      leaderboard + decision + weights of epoch e (and latest.json)
    <public>/kings/<model hash>.npz       weights (plain tensors) of every model ever crowned; only kings are
                                          published (kings from before npz publishing: <model hash>.dvw)
    <public>/kings/index.json             [{epoch, hotkey, uid, model, digest, file, crowned_at_block, score_pct,
                                            commitment}]
    <public>/schedule.json                epoch parameters, locked extensions, current/next window (every poll)

Non-king weights, envelopes, outputs and error details are never published. Anyone can check a published
king: the canonical tensor digest of kings/<hash>.npz (niome.dv.bundle.canonical_digest) equals the index's
``digest``, which validators verified against the miner's committed .dvw before scoring it.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from ..dv import bundle as B
from .king import Entry


def pct(x) -> float:
    return round(100.0 * float(x), 2)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def submissions_doc(epoch: int, close_block: int, entries: list[Entry], schedule: Optional[dict] = None) -> dict:
    return {"epoch": epoch, "close_block": close_block, **({"schedule": schedule} if schedule else {}),
            "submissions": [{"hotkey": e.hotkey, "uid": e.uid, "commit_block": e.first_seen_block,
                             "model": e.model_hash, "url": e.url, "status": e.status}
                            for e in sorted(entries, key=lambda x: (x.first_seen_block, x.hotkey))
                            if not e.is_base and not e.is_king]}


def leaderboard(entries: list[Entry], king: Optional[Entry], base: Optional[Entry], comps: dict) -> list[dict]:
    ks = king.score if king is not None and king.valid else None
    rows = []
    ranked = sorted(entries, key=lambda e: (not e.valid, -e.score, not e.is_king, e.first_seen_block, e.hotkey))
    for i, e in enumerate(ranked):
        rows.append({
            "rank": i + 1, "uid": e.uid, "hotkey": e.hotkey, "model": e.model_hash, "status": e.status,
            "king": e is king, "defending": e.is_king, "base": e.is_base,
            "score_pct": pct(e.score) if e.valid else 0.0,
            "components_pct": {k: pct(v) for k, v in comps.get(id(e), {}).items()},
            "vs_king_pct": pct(e.score / ks) if e.valid and ks else None,
            "vs_base_pct": pct(e.score / base.score) if e.valid and base is not None and base.valid and base.score
            else None,
            "duplicate_of": e.duplicate_of or None,
        })
    return rows


def publish_schedule(public_dir: str, doc: dict) -> str:
    """<public>/schedule.json: epoch parameters, locked extensions, current/next window (miners read it)."""
    p = os.path.join(public_dir, "schedule.json")
    write_json(p, doc)
    return p


def publish_payments(public_dir: str, spent: dict) -> str:
    """<public>/payments.json: fee payments already used up {"<block>-<idx>": {"epoch", "hotkey"}}."""
    p = os.path.join(public_dir, "payments.json")
    write_json(p, {"spent": spent})
    return p


def publish_board(public_dir: str, epoch: int, doc: dict) -> str:
    p = os.path.join(public_dir, "periodic", f"epoch_{epoch}.json")
    write_json(p, doc)
    write_json(os.path.join(public_dir, "periodic", "latest.json"), doc)
    return p


def publish_submissions(public_dir: str, doc: dict) -> str:
    p = os.path.join(public_dir, "submissions", f"epoch_{doc['epoch']}.json")
    write_json(p, doc)
    return p


def publish_king(public_dir: str, epoch: int, e: Entry, block: int) -> str:
    """Publish the crowned weights as kings/<model hash>.npz (once per model) and append to the kings index.
    The npz holds the plain tensors (np.load(..., allow_pickle=False)); its canonical tensor digest is the
    index's ``digest``."""
    kd = os.path.join(public_dir, "kings")
    os.makedirs(kd, exist_ok=True)
    digest = e.digest or e.model_hash
    path = os.path.join(kd, e.model_hash + ".npz")
    if not os.path.exists(path):
        w = B.load_npz_weights(e.npz_path)
        if B.canonical_digest(w) != digest:
            raise RuntimeError("king weights do not match its tensor digest")
        tmp = path + ".tmp.npz"
        np.savez(tmp, **w)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    idx_path = os.path.join(kd, "index.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    if not any(r["model"] == e.model_hash for r in idx):
        idx.append({"epoch": epoch, "hotkey": e.hotkey, "uid": e.uid, "model": e.model_hash,
                    "file": os.path.basename(path), "crowned_at_block": block, "score_pct": pct(e.score),
                    "commitment": e.commitment or None})
        write_json(idx_path, idx)
    return path


def load_published_king(public_dir: str, model_hash: str, base: dict,
                        digest: Optional[str] = None) -> Optional[B.DVModel]:
    """A published king, re-validated like any submission and verified against its tensor digest (None if
    missing or tampered). kings/<hash>.npz; kings crowned before npz publishing are kings/<hash>.dvw."""
    want = digest or model_hash
    p = os.path.join(public_dir, "kings", model_hash)
    try:
        if os.path.exists(p + ".npz"):
            m = B.load(B.pack(B.load_npz_weights(p + ".npz")), base=base)   # full .dvw validation
        elif os.path.exists(p + ".dvw"):
            with open(p + ".dvw", "rb") as fh:
                m = B.load(fh.read(), base=base)
            return m if model_hash in (m.file_sha256, m.sha256) else None
        else:
            return None
    except (B.BundleError, OSError, ValueError):
        return None
    return m if m.sha256 == want else None
