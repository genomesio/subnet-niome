"""niome-miner: package, check, seal and commit a fine-tuned DeepVariant model.

    niome-miner export-base base.npz --dv-root /opt/dv-root     # stock WGS weights to start from
    niome-miner pack model.npz --out model.dvw [--name N]       # npz of all 378 tensors -> .dvw
    niome-miner validate model.dvw --base base.npz              # the validator's exact checks
    niome-miner eval model.dvw --task work/t --base base.npz --dv-root ...   # any component's task (niome-task)
    niome-miner seal model.dvw --out model.env --netuid N --key-source https://val/validator_key.json
    niome-miner pay --netuid N --wallet.name M                  # submission fee (0.2 TAO) for the open window
    niome-miner submit --envelope model.env --url https://host/model.env --payment B-I --netuid N ...
    niome-miner submit --envelope model.env --url ... --pay     # pay the fee and commit in one go
    niome-miner status --netuid N --wallet.hotkey H

``seal`` encrypts the .dvw to every permitted validator key found in the key sources (--key-source or
NIOME_KEY_SOURCES; each validator serves <public>/validator_key.json), bound to your hotkey, the
epoch whose submission window is open, and the model hash. Host the envelope anywhere; the commitment
carries only hashes and the URL. Everyone can see *that* you submitted; your weights stay private
unless you become king, in which case validators publish them.

Submission fee: each epoch, a hotkey's entry is evaluated only if the selected commitment references a fee
transfer (``pay`` prints the reference, ``<block>-<extrinsic index>``) made from the hotkey's coldkey.
The ``submit`` command preserves legacy re-commits through block 9,637,000. After that block, it
allows one commitment per hotkey per epoch. A payment is used up only when it backs an entry at an
epoch's close; a payment that backed nothing stays valid for later epochs.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys

from ..chain.base import PAYMENT_RE, Submission
from ..config import CHANNEL_PERIODIC, Config
from ..dv import bundle as B
from ..privacy.envelope import MAGIC, seal
from ..validator.intake import validator_keys
from ..validator.schedule import Schedule


def target_epoch(block: int, cfg: Config) -> int:
    return Schedule(cfg.epoch).submission_epoch(block)


def seal_for_chain(chain, data: bytes, hotkey: str, cfg: Config, sources=None, allow_file: bool = False):
    m = B.load(data)
    keys = validator_keys(chain, sources=sources, allow_file=allow_file)
    if not keys:
        raise SystemExit("no validator envelope keys found; set --key-source or NIOME_KEY_SOURCES")
    epoch = target_epoch(chain.current_block(), cfg)
    return seal(data, hotkey, epoch, m.file_sha256, keys), epoch, m.file_sha256, sorted(keys)


def with_published_extensions(cfg: Config, url: str, allow_file: bool = False) -> Config:
    """Use the epoch extensions a validator has locked (its <public>/schedule.json)."""
    import dataclasses
    from ..privacy.envelope import fetch
    doc = json.loads(fetch(url, max_bytes=256 * 1024, timeout=30, allow_file=allow_file))
    for k in ("genesis_block", "epoch_blocks", "submission_close_offset", "seed_delay_blocks",
              "recommit_until_block"):
        if doc.get(k) != getattr(cfg.epoch, k):
            raise SystemExit(f"schedule source disagrees with the config on {k} ({doc.get(k)} vs "
                             f"{getattr(cfg.epoch, k)}); update niome")
    ext = tuple(tuple(int(x) for x in t) for t in doc.get("extensions", []))
    return dataclasses.replace(cfg, epoch=dataclasses.replace(cfg.epoch, extensions=ext))


def pay_fee(chain, wallet, cfg: Config) -> tuple[str, int]:
    """Transfer the submission fee from the wallet's coldkey; returns (payment reference, epoch whose window it was made in)."""
    if not cfg.fee.address:
        raise SystemExit("no fee address configured (config fee.address)")
    ref = chain.transfer(wallet, cfg.fee.address, cfg.fee.amount_rao)
    return ref, Schedule(cfg.epoch).submission_epoch(int(ref.split("-")[0]))


def envelope_header(env: bytes) -> dict:
    if env[:4] != MAGIC:
        raise SystemExit("not a v2 envelope")
    (n,) = struct.unpack(">I", env[4:8])
    return json.loads(env[8:8 + n])


def _chain(a):
    if a.mock:
        from ..chain.mock import MockChain, MockWallet
        return MockChain(a.mock, a.netuid), MockWallet(a.wallet_hotkey)
    import bittensor as bt
    from ..chain.bittensor_chain import BittensorChain
    return BittensorChain(a.netuid, a.network), bt.Wallet(name=a.wallet_name, hotkey=a.wallet_hotkey)


def _hk(wallet):
    return getattr(wallet, "hotkey_ss58", None) or wallet.hotkey.ss58_address


def ensure_one_submission(chain, hotkey: str, epoch: int, schedule: Schedule, current_block: int,
                          recommit_until_block: int) -> None:
    """After the legacy cutoff, prevent replacing a commitment within an epoch."""
    if current_block <= recommit_until_block:
        return
    start_block = schedule.start(epoch) if epoch == 0 else schedule.close(epoch - 1)
    for rec in chain.commitments_in_window(CHANNEL_PERIODIC, start_block, current_block, first=False):
        if rec.hotkey == hotkey and rec.commit_block is not None and schedule.accepts(epoch, rec.commit_block):
            raise SystemExit(
                f"hotkey already committed for epoch {epoch} at block {rec.commit_block}; "
                "only one submission per hotkey per epoch is allowed"
            )


def _rt(a, cfg):
    from ..dv.runtime import DVRuntime
    return DVRuntime(backend=a.dv_backend or cfg.dv.backend, root=a.dv_root or cfg.dv.root,
                     threads=cfg.dv.threads, batch_size=cfg.dv.batch_size, timeout_s=cfg.dv.timeout_s)


def main(argv=None):
    import hashlib
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export-base", "pack", "validate", "eval", "seal", "pay", "submit", "status"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--base")
    ap.add_argument("--task")
    ap.add_argument("--name", default="")
    ap.add_argument("--out")
    ap.add_argument("--envelope")
    ap.add_argument("--url")
    ap.add_argument("--payment", help="fee payment reference <block>-<extrinsic index> (from `pay`)")
    ap.add_argument("--pay", action="store_true", help="submit: pay the fee first and reference it")
    ap.add_argument("--dv-root")
    ap.add_argument("--dv-backend", choices=["chroot", "docker"])
    ap.add_argument("--netuid", type=int, default=0)
    ap.add_argument("--network", default="finney")
    ap.add_argument("--wallet.name", dest="wallet_name", default="default")
    ap.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    ap.add_argument("--config")
    ap.add_argument("--mock", help="MockChain JSON file")
    ap.add_argument("--key-source", dest="key_sources", action="append",
                    help="URL of a validator_key.json (or a combined key list); repeatable. "
                         "Default: env NIOME_KEY_SOURCES (comma-separated)")
    ap.add_argument("--schedule-source", default=os.environ.get("NIOME_SCHEDULE_SOURCE", ""),
                    help="URL of a validator's schedule.json, to pick up epoch extensions (default: env "
                         "NIOME_SCHEDULE_SOURCE; else the config's extensions)")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config)
    if a.schedule_source and a.cmd in ("seal", "pay", "submit", "status"):
        cfg = with_published_extensions(cfg, a.schedule_source, allow_file=bool(a.mock))
    if a.cmd in ("export-base", "pack", "validate", "eval", "seal") and not a.path:
        ap.error("path required")

    if a.cmd == "export-base":
        _rt(a, cfg).export_base(a.path)
        B.base_weights(a.path)
        print(f"base weights -> {a.path} (digest {B.SPEC['base_digest']})")
        return 0
    if a.cmd == "pack":
        data = B.pack(B.load_npz_weights(a.path), name=a.name)
        m = B.load(data, base=B.base_weights(a.base) if a.base else None)
        out = a.out or os.path.splitext(a.path)[0] + ".dvw"
        with open(out, "wb") as fh:
            fh.write(data)
        print(json.dumps({"out": out, "model_hash": m.file_sha256, "tensor_digest": m.sha256, "bytes": len(data),
                          **m.stats}, indent=1))
        return 0
    if a.cmd == "validate":
        try:
            with open(a.path, "rb") as fh:
                m = B.load(fh.read(), base=B.base_weights(a.base) if a.base else None)
        except B.BundleError as e:
            print(f"INVALID: {e}")
            return 1
        print(json.dumps({"model_hash": m.file_sha256, "tensor_digest": m.sha256, "bytes": m.size,
                          "manifest": m.manifest, **m.stats}, indent=1))
        if a.base and m.stats.get("global_rel", 1) < cfg.epoch.min_delta:
            print("WARNING: weights are (nearly) the base; validators reject this as base-copy")
        return 0
    if a.cmd == "eval":
        # the validator's exact path: the task's own component and params, DeepVariant per task.json call mode
        from ..components import get
        from ..components.base import read_task
        from ..validator.evaluate import run_models
        if not a.task:
            ap.error("--task required")
        rt = _rt(a, cfg)
        base = B.base_weights(a.base)
        with open(a.path, "rb") as fh:
            m = B.load(fh.read(), base=base)
        doc = read_task(a.task)
        comp, params = get(doc["component"], cfg.paths), doc["params"]
        npz = m.save_npz(os.path.join(rt.host(""), "miner_eval.npz"))
        res = {}
        try:
            name = "miner_" + hashlib.sha256(os.path.abspath(a.task).encode()).hexdigest()[:12]
            for key, ev, err in run_models(comp, params, a.task, rt, os.path.join(a.task, "eval_runs"), name,
                                           [("base", None), ("miner_" + m.sha256[:16], npz)]):
                label = "base" if key == "base" else "model"
                if ev is None:
                    print(f"{label:6s} FAILED: {err}")
                    continue
                res[label] = (ev, comp.score(ev.counts.sum(0), params))
        finally:
            os.remove(npz)
        for label, (ev, (score, comps)) in res.items():
            print(f"{label:6s} composite {score:.4f}  " + "  ".join(
                f"{k} {float(v):.3f}" for k, v in comps.items() if isinstance(v, (int, float))))
        if len(res) == 2 and comp.name == doc["component"]:
            from ..components.base import paired_bootstrap
            from ..seeding import rng
            d, lo, hi, p = paired_bootstrap(res["model"][0].counts, res["base"][0].counts, cfg.epoch.bootstrap_reps,
                                            rng("miner-eval", m.sha256), lambda t: comp.score_batch(t, params),
                                            cfg.epoch.bootstrap_alpha, score=lambda t: comp.score(t, params)[0])
            print(f"model - base: {d:+.4f}, {100 * (1 - cfg.epoch.bootstrap_alpha):.0f}% CI [{lo:+.4f}, {hi:+.4f}]; "
                  f"would dethrone stock DeepVariant: {d >= cfg.epoch.margin and lo > 0}")
        return 0

    chain, wallet = _chain(a)
    hk = _hk(wallet)
    sched = Schedule(cfg.epoch)
    if a.cmd == "status":
        block = chain.current_block()
        e = sched.submission_epoch(block)
        print(f"block {block}: submission window open for epoch {e}, closes at block {sched.close(e)} "
              f"(~{sched.seconds_until(block, sched.close(e)) / 3600:.1f} h); epoch length {sched.blocks(e)} blocks")
        if cfg.fee.required(e):
            print(f"fee: {cfg.fee.amount_rao / 1e9:g} TAO to {cfg.fee.address} per evaluated entry")
        for r in chain.commitments(CHANNEL_PERIODIC):
            if r.hotkey == hk:
                print(f"commit_block={r.commit_block} {r.plaintext}")
        return 0
    if a.cmd == "pay":
        ref, e = pay_fee(chain, wallet, cfg)
        print(f"paid {cfg.fee.amount_rao / 1e9:g} TAO to {cfg.fee.address} (epoch {e} window): payment {ref}\n"
              f"submit with --payment {ref}; valid until it backs an entry at an epoch's close "
              f"(next close: block {sched.close(e)})")
        return 0
    if a.cmd == "seal":
        with open(a.path, "rb") as fh:
            data = fh.read()
        env, epoch, model, rec = seal_for_chain(chain, data, hk, cfg, sources=a.key_sources,
                                                allow_file=bool(a.mock))
        out = a.out or a.path + f".e{epoch}.env"
        with open(out, "wb") as fh:
            fh.write(env)
        print(f"sealed for epoch {epoch} to {len(rec)} validators -> {out} "
              f"(model {model}, envelope {hashlib.sha256(env).hexdigest()})")
        return 0
    if a.cmd == "submit":
        if not (a.envelope and a.url):
            ap.error("--envelope and --url are required")
        with open(a.envelope, "rb") as fh:
            env_bytes = fh.read()
        hdr = envelope_header(env_bytes)
        if hdr["hotkey"] != hk:
            raise SystemExit("envelope was sealed for a different hotkey")
        current_block = chain.current_block()
        if hdr["epoch"] != target_epoch(current_block, cfg):
            raise SystemExit("envelope targets a different epoch; re-seal")
        ensure_one_submission(chain, hk, hdr["epoch"], sched, current_block,
                              cfg.epoch.recommit_until_block)
        payment = a.payment
        if a.pay:
            if payment:
                ap.error("--pay and --payment are exclusive")
            payment, _ = pay_fee(chain, wallet, cfg)
            print(f"fee paid: payment {payment}")
        if payment:
            if not PAYMENT_RE.match(payment):
                ap.error("--payment must look like <block>-<extrinsic index>")
            if int(payment.split("-")[0]) > chain.current_block():
                raise SystemExit(f"payment {payment} is in a future block")
        elif cfg.fee.required(hdr["epoch"]):
            raise SystemExit("this epoch requires a submission fee: run `niome-miner pay` and pass --payment, "
                             "or use --pay")
        sub = Submission(hdr["epoch"], hdr["model"], hashlib.sha256(env_bytes).hexdigest(), a.url, payment)
        chain.commit(wallet, sub.encode(), channel=CHANNEL_PERIODIC)
        print(f"committed on channel {CHANNEL_PERIODIC}: {sub.encode()}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
