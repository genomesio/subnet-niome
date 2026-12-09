"""Turn channel-0 commitments (read at the epoch's close block) into verified private models.

commitment -> Submission -> fetch envelope to a file (pinned IP, deadline, size cap, retries)
-> envelope sha256 == committed -> decrypt to a 0600 file (binding: hotkey, epoch, model hash)
-> sha256 of the .dvw == committed model hash (anything else, e.g. a tensor digest, is discarded)
-> .dvw validation (numpy only) -> weights.npz (private; published as the king's npz if crowned)
+ delta-from-base sketch and tensor digest for copy checks. The decrypted .dvw is deleted.
Every step is wrapped: no malformed input can raise out of intake (C1).
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from ..chain.base import CommitmentError, Submission
from ..config import CHANNEL_PERIODIC, Config
from ..dv import bundle as B
from ..privacy.envelope import (EnvelopeError, ValidatorKey, decode_key_ad, fetch, fetch_retry,
                                open_envelope_file, sha256_file)
from .king import Entry

KEY_FILE = "validator_key.json"

def submissions(chain, epoch: int, start_block: int, close_block: int, recommit_until_block: int,
                accepts, state, log=print) -> list[tuple[Entry, Submission]]:
    """Select legacy latest writes through the cutoff and first writes afterward."""
    out = []
    end_block = close_block - 1
    legacy = []
    log(f"[intake] reading commitments for epoch {epoch} from blocks {start_block}-{end_block}", flush=True)
    if start_block <= recommit_until_block:
        log(f"[intake] reading legacy commitments through recommit_until_block {recommit_until_block}", flush=True)
        legacy = chain.commitments_in_window(
            CHANNEL_PERIODIC, start_block, min(end_block, recommit_until_block), first=False)
        log(f"[intake] {len(legacy)} legacy commitments through recommit_until_block {recommit_until_block}", flush=True)
    hotkeys = {rec.hotkey for rec in legacy}
    selected = list(legacy)
    if end_block > recommit_until_block:
        first_block = max(start_block, recommit_until_block + 1)
        log(f"[intake] reading new commitments from blocks {first_block}-{end_block}", flush=True)
        selected.extend(
            rec for rec in chain.commitments_in_window(
                CHANNEL_PERIODIC, first_block, end_block, first=True)
            if rec.hotkey not in hotkeys
        )
        log(f"[intake] {len(selected) - len(legacy)} new commitments from blocks {first_block}-{end_block}", flush=True)
        
    selected.sort(key=lambda r: (r.commit_block if r.commit_block is not None else 1 << 62, r.hotkey))
    for rec in selected:
        if rec.plaintext is None:
            log(f"[intake] ignore {rec.hotkey[:12]}: commitment payload could not be recovered", flush=True)
            continue
        if rec.commit_block is None:
            log(f"[intake] ignore {rec.hotkey[:12]}: commitment block is unavailable", flush=True)
            continue
        try:
            sub = Submission.decode(rec.plaintext)
        except CommitmentError as e:
            log(f"[intake] ignore {rec.hotkey[:12]}: {e}", flush=True)
            continue
        if sub.epoch != epoch or not accepts(rec.commit_block):
            continue
        fs = state.observe(rec.hotkey, rec.commit_block)
        out.append((Entry(rec.hotkey, rec.uid, sub.model_hash, fs, url=sub.url,
                          commitment=rec.plaintext.strip()), sub))
    return out


def open_submission(e: Entry, sub: Submission, key: ValidatorKey, me: str, priv_dir: str,
                    base: dict, base_sketch: np.ndarray, allow_file: bool = False) -> Entry:
    try:
        return _open(e, sub, key, me, priv_dir, base, base_sketch, allow_file)
    except Exception as ex:  # noqa: BLE001  fail closed per entry, never stall the epoch
        return e.fail("invalid", f"{type(ex).__name__}: {ex}")


def _open(e, sub, key, me, priv_dir, base, base_sketch, allow_file):
    os.makedirs(priv_dir, mode=0o700, exist_ok=True)
    tag = f"{e.hotkey[:16]}_{e.model_hash[:16]}"
    env, dvw = os.path.join(priv_dir, tag + ".env"), os.path.join(priv_dir, tag + ".dvw")
    try:
        try:
            fetch_retry(sub.url, env, retries=3, allow_file=allow_file)
        except EnvelopeError as ex:
            return e.fail("fetch", str(ex))
        if sha256_file(env) != sub.envelope_hash:
            return e.fail("hash", "envelope sha256 does not match the commitment")
        try:
            open_envelope_file(env, dvw, key, me, e.hotkey, sub.epoch, sub.model_hash)
        except EnvelopeError as ex:
            return e.fail("no-key" if "recipient" in str(ex) else "decrypt", str(ex))
        finally:
            os.remove(env)
        if sha256_file(dvw) != e.model_hash:
            return e.fail("hash", ".dvw sha256 does not match the committed model hash")
        with open(dvw, "rb") as fh:
            data = fh.read()
        try:
            m = B.load(data, base=base)
        except B.BundleError as ex:
            return e.fail("invalid", str(ex))
        del data
        e.digest = m.sha256
        e.delta = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.stats.items()}
        e.sketch = B.delta_sketch(m.weights, base)
        e.npz_path = m.save_npz(os.path.join(priv_dir, tag + ".npz"))
        os.chmod(e.npz_path, 0o600)
        e.valid, e.status = True, "ok"
        return e
    finally:
        if os.path.exists(dvw):
            os.remove(dvw)


def copy_checks(entries: list[Entry], king: Optional[Entry], recent: list[tuple[str, str, np.ndarray]],
                cfg: Config) -> None:
    """recent: (hotkey, tensor digest, sketch) of recent kings.
    - delta from base below min_delta -> base-copy (re-submitting stock DeepVariant)
    - delta cosine >= copy_cosine vs the defending king or a recent king of another hotkey -> near-copy
    The defending king is never checked against itself; exact duplicates are handled by dedupe."""
    refs = list(recent)
    if king is not None and king.sketch is not None and not king.is_base:
        refs.append((king.hotkey, king.digest or king.model_hash, king.sketch))
    for e in entries:
        if not e.valid or e.is_king or e.is_base:
            continue
        if e.delta.get("global_rel", 1.0) < cfg.epoch.min_delta:
            e.fail("base-copy", "weights are (nearly) the unmodified base")
            continue
        for hk, h, sk in refs:
            if hk == e.hotkey or h == (e.digest or e.model_hash) or sk is None:
                continue
            if B.sketch_cosine(e.sketch, sk) >= cfg.epoch.copy_cosine:
                e.duplicate_of = hk
                e.fail("near-copy", f"delta cosine >= {cfg.epoch.copy_cosine} vs king {h[:12]}")
                break


def publish_key(public_dir: str, key: ValidatorKey, me: str, log=print) -> bool:
    """Write <public>/validator_key.json atomically. No wallet or chain access needed."""
    os.makedirs(public_dir, exist_ok=True)
    path = os.path.join(public_dir, KEY_FILE)
    doc = {"hotkey": me, "key": key.advert()}
    try:
        with open(path) as fh:
            if json.load(fh) == doc:
                return False
    except (OSError, ValueError):
        pass
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)
    log(f"[keys] published envelope key for {me[:12]} -> {path}", flush=True)
    return True


def _parse_key_doc(doc) -> dict[str, str]:
    """Accepts one {"hotkey","key"} doc, a list of them, or {hotkey: advert}."""
    if isinstance(doc, dict) and "hotkey" in doc and "key" in doc:
        doc = [doc]
    if isinstance(doc, list):
        return {d["hotkey"]: d["key"] for d in doc
                if isinstance(d, dict) and "hotkey" in d and "key" in d}
    if isinstance(doc, dict):
        return {k: v for k, v in doc.items() if isinstance(k, str)}
    return {}


def validator_keys(chain, block: Optional[int] = None, log=print, sources=None,
                   allow_file: bool = False) -> dict[str, bytes]:
    """Envelope keys of permitted validators, read from key URLs only.
    sources: list of URLs, default from env NIOME_KEY_SOURCES (comma-separated).
    ``chain`` is used only to read validator permits (read-only, no signing)."""
    if sources is None:
        sources = [s for s in os.environ.get("NIOME_KEY_SOURCES", "").split(",") if s.strip()]
    permit = {n.hotkey for n in chain.neurons(block) if n.validator_permit}
    out: dict[str, bytes] = {}
    for url in sources:
        try:
            doc = json.loads(fetch(url.strip(), max_bytes=256 * 1024, timeout=30, allow_file=allow_file))
            ads = _parse_key_doc(doc)
        except Exception as ex:  # noqa: BLE001
            log(f"[keys] source {url} failed: {type(ex).__name__}: {ex}", flush=True)
            continue
        for hk, ad in ads.items():
            if hk not in permit:
                continue
            try:
                out[hk] = decode_key_ad(ad)
            except EnvelopeError as ex:
                log(f"[keys] ignore {hk[:12]}: {ex}", flush=True)
    return out