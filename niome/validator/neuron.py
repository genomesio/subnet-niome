"""niome-validator: long-running validator loop (periodic 2-3 day epochs).

    niome-validator --netuid N --wallet.name V --wallet.hotkey H --workdir /data/svs \
        --public /srv/svs-public --dv-root /opt/dv-root [--mock chain.json]

Each poll: advertise the envelope key if needed, evaluate the newest epoch whose seed block
exists (at most EpochSpec.max_attempts non-RPC failures per epoch; failures keep the previous
weights), and (re)assert weights. Every chain call is guarded: an RPC error skips the poll, it
never kills the loop.
"""
from __future__ import annotations

import argparse
import os
import time

from ..config import PROTOCOL_VERSION, Config
from ..dv import bundle as B
from ..dv.runtime import DVRuntime
from ..privacy.envelope import ValidatorKey
from ..tasks.source import verify_resources
from .epoch import NotReady, latest_weights, owner_hotkey, run_epoch
from .intake import publish_key
from .publish import publish_schedule
from .king import to_uid_vector
from .schedule import Schedule, adopt, dump_extensions
from .state import State

WEIGHT_VERSION = 1002


def hotkey_of(wallet) -> str:
    return getattr(wallet, "hotkey_ss58", None) or wallet.hotkey.ss58_address


def _is_transient_rpc_error(ex: Exception) -> bool:
    try:
        import bittensor as bt
    except ImportError:
        return False
    cause: BaseException | None = ex
    while cause is not None:
        if isinstance(cause, (bt.RpcConnectionError, bt.ConnectionNotReady)):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def weight_vector(chain, state: State, cfg: Config):
    neurons = chain.neurons()
    hw = latest_weights(state) or {owner_hotkey(chain, cfg): 1.0}
    return to_uid_vector(hw, neurons, cfg.epoch.owner_uid)


def set_weights(chain, wallet, state: State, cfg: Config, log=print):
    uids, w = weight_vector(chain, state, cfg)
    chain.set_weights(wallet, uids, w, version_key=WEIGHT_VERSION)
    state.last_weights_block = chain.current_block()
    state.save()
    log(f"[validator] weights set at block {state.last_weights_block}: "
        + ", ".join(f"{u}:{x:.3f}" for u, x in zip(uids, w)), flush=True)


def lock_schedule(cfg: Config, state: State, block: int, log=print) -> Schedule:
    """Take configured epoch extensions that move no passed boundary; persist the locked set."""
    locked = state.locked_extensions()
    ext = adopt(cfg.epoch, locked, block, log)
    if state.extensions is None or ext != locked:
        state.extensions = dump_extensions(ext)
        state.save()
    return Schedule(cfg.epoch, ext)


def step(chain, cfg: Config, state: State, workdir: str, public_dir: str, wallet, key: ValidatorKey,
         base: dict, rt: DVRuntime, allow_file=False, log=print):
    me = hotkey_of(wallet)
    try:
        block = chain.current_block()
    except Exception as ex:  # noqa: BLE001
        log(f"[validator] chain unavailable: {type(ex).__name__}: {ex}", flush=True)
        return
    try:
        publish_key(public_dir, key, me, log)
    except Exception as ex:  # noqa: BLE001
        log(f"[validator] key advert failed: {ex}", flush=True)
    sched = lock_schedule(cfg, state, block, log)
    try:
        publish_schedule(public_dir, sched.doc(block))
    except Exception as ex:  # noqa: BLE001
        log(f"[validator] schedule publish failed: {ex}", flush=True)
    e = sched.epoch_of(block)
    target = e if block >= sched.seed_block(e) else e - 1
    changed = False
    tries = state.attempts.get(str(target), 0)
    # log(f"[validator] epoch = {e}, target = {target} at block {block}", flush=True)
    if target >= 0 and str(target) not in state.epochs and tries < cfg.epoch.max_attempts:
        try:
            log(f"[validator] epoch {target} at block {block} (attempt {tries + 1})", flush=True)
            run_epoch(chain, cfg, state, target, workdir, key, me, public_dir, base, rt, allow_file=allow_file,
                      log=log)
            changed = True
        except NotReady as ex:
            log(f"[validator] epoch {target} not ready: {ex}", flush=True)
        except Exception as ex:  # noqa: BLE001  keep the loop (and weight setting) alive
            if _is_transient_rpc_error(ex):
                state.save()
                log(f"[validator] epoch {target} RPC unavailable; retrying without consuming an attempt: "
                    f"{type(ex).__name__}: {ex}", flush=True)
            else:
                state.attempts[str(target)] = tries + 1
                state.save()
                log(f"[validator] epoch {target} failed ({tries + 1}/{cfg.epoch.max_attempts}): "
                    f"{type(ex).__name__}: {ex}", flush=True)
    try:
        if changed or chain.current_block() - state.last_weights_block >= cfg.epoch.weights_interval_blocks:
            set_weights(chain, wallet, state, cfg, log)
    except Exception as ex:  # noqa: BLE001
        # pass
        log(f"[validator] set_weights failed: {type(ex).__name__}: {ex}", flush=True)


def check_dirs(workdir: str, public_dir: str):
    w, p = os.path.realpath(workdir), os.path.realpath(public_dir)
    if w == p or w.startswith(p + os.sep) or p.startswith(w + os.sep):
        raise SystemExit("--workdir and --public must not overlap (private data would be served)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="finney")
    ap.add_argument("--wallet.name", dest="wallet_name", default="default")
    ap.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    ap.add_argument("--workdir", required=True, help="private working directory (tasks, state, key)")
    ap.add_argument("--public", required=True, help="public directory (submissions, leaderboards, king); serve it")
    ap.add_argument("--key", help="X25519 envelope key file (default <workdir>/envelope.key, mode 0600)")
    ap.add_argument("--config")
    ap.add_argument("--dv-root", help="unpacked DeepVariant 1.10.0 rootfs (chroot backend)")
    ap.add_argument("--dv-backend", choices=["chroot", "docker"])
    ap.add_argument("--base-npz", help="base weights (default <workdir>/base.npz, exported on first start)")
    ap.add_argument("--mock", help="use a MockChain JSON file instead of subtensor (allows file:// envelopes)")
    ap.add_argument("--skip-resource-check", action="store_true", help="dev only")
    ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    check_dirs(a.workdir, a.public)
    dv = {k: v for k, v in (("root", a.dv_root), ("backend", a.dv_backend)) if v}
    cfg = Config.load(a.config, **({"dv": dv} if dv else {}))
    if not a.skip_resource_check:
        verify_resources(cfg)
    rt = DVRuntime(backend=cfg.dv.backend, root=cfg.dv.root, image=cfg.dv.image, threads=cfg.dv.threads,
                   batch_size=cfg.dv.batch_size, min_len=cfg.match.sizefilt, timeout_s=cfg.dv.timeout_s,
                   candidates=cfg.dv.candidates, postprocess=cfg.dv.postprocess)
    base_npz = a.base_npz or os.path.join(a.workdir, "base.npz")
    if not os.path.exists(base_npz):
        os.makedirs(a.workdir, exist_ok=True)
        rt.export_base(base_npz)
    base = B.base_weights(base_npz)
    if a.mock:
        from ..chain.mock import MockChain, MockWallet
        chain, wallet = MockChain(a.mock, a.netuid), MockWallet(a.wallet_hotkey)
    else:
        import bittensor as bt
        from ..chain.bittensor_chain import BittensorChain
        chain = BittensorChain(a.netuid, a.network)
        wallet = bt.Wallet(name=a.wallet_name, hotkey=a.wallet_hotkey)
    key = ValidatorKey.load_or_create(a.key or os.path.join(a.workdir, "envelope.key"))
    state = State.load(os.path.join(a.workdir, "state.json"))
    while True:
        step(chain, cfg, state, a.workdir, a.public, wallet, key, base, rt, allow_file=bool(a.mock))
        if a.once:
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
