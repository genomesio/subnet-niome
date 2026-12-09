"""niome-validator: long-running validator loop (periodic 2-3 day epochs).

Only the subnet owner's validator evaluates; every other validator copies its weights.

    niome-validator --role owner --netuid N --wallet.name V --wallet.hotkey H --workdir /data/svs \
        --public /srv/svs-public --dv-root /opt/dv-root [--mock chain.json]
    niome-validator --netuid N --wallet.name V --wallet.hotkey H --workdir /data/svs-follow   # follower

owner     (hotkey of EpochSpec.owner_uid) each poll: advertise the envelope key, build the newest epoch's task
          with the configured task component, evaluate it (at most EpochSpec.max_attempts tries per epoch;
          failures keep the previous weights), publish, and (re)assert weights.
follower  (default) each poll: read the owner's weight row on chain, map it by hotkey onto the current
          metagraph (a deregistered hotkey's share goes to the owner uid) and set the same weights, whenever
          the owner's row changes and at least every weights_interval_blocks. An empty owner row burns to the
          owner uid. Needs no DeepVariant, resources, envelope key or public directory.
Every chain call is guarded: an RPC error skips the poll, it never kills the loop.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Optional

from ..config import Config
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

    
def owner_vector(chain, cfg: Config, block=None) -> tuple[list[int], list[float], Optional[int]]:
    """The owner validator's on-chain weight row as a uid vector for the metagraph at ``block`` (head if None),
    plus the block the owner last set it. Uids are resolved to hotkeys with the metagraph of the block the owner
    set them, so the share of a hotkey that has since deregistered (or whose uid changed hands) goes to the
    owner uid instead of the uid's new holder. No row: everything to the owner uid (burn)."""
    owner = owner_hotkey(chain, cfg, block)
    row = chain.weights_of(owner, block)
    at = chain.last_weights_block(owner, block)
    neurons = chain.neurons(block)
    if not row:
        return [cfg.epoch.owner_uid], [1.0], at
    if at is not None and not chain.state_available(at):
        # a pruned node would answer with head state, mapping a deregistered king's uid to its new holder
        raise RuntimeError(f"chain state at block {at} (the owner's row) is not available; keeping weights")
    then = {n.uid: n.hotkey for n in chain.neurons(at if at is not None else block)}
    hw: dict[str, float] = {}
    for uid, x in row.items():
        hk = then.get(uid, owner)
        hw[hk] = hw.get(hk, 0.0) + x
    uids, w = to_uid_vector(hw, neurons, cfg.epoch.owner_uid)
    return uids, w, at


def follow(chain, cfg: Config, state: State, wallet, log=print) -> bool:
    """Follower poll: copy the owner's weights when its row changed or the re-assert interval passed."""
    try:
        block = chain.current_block()
        uids, w, at = owner_vector(chain, cfg, block)      # every read at one block
    except Exception as ex:  # noqa: BLE001
        log(f"[follower] chain unavailable: {type(ex).__name__}: {ex}", flush=True)
        return False
    changed = at is not None and at != state.followed_block
    if not changed and state.last_weights_block and \
            block - state.last_weights_block < cfg.epoch.weights_interval_blocks:
        return False
    try:
        chain.set_weights(wallet, uids, w, version_key=WEIGHT_VERSION)
    except Exception as ex:  # noqa: BLE001
        log(f"[follower] set_weights failed: {type(ex).__name__}: {ex}", flush=True)
        return False
    state.last_weights_block, state.followed_block = block, at
    state.save()
    log(f"[follower] copied owner row (set at block {at}) at block {block}: "
        + ", ".join(f"{u}:{x:.3f}" for u, x in zip(uids, w)), flush=True)
    return True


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


def step(chain, cfg: Config, state: State, workdir: str, public_dir: str, wallet, key,
         base: dict, rt, allow_file=False, log=print):
    """Owner poll."""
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
    ap.add_argument("--role", choices=["owner", "follower"], default="follower",
                    help="owner: build, evaluate and set weights (the subnet owner's validator only); "
                         "follower (default): copy the owner's on-chain weights")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="finney")
    ap.add_argument("--wallet.name", dest="wallet_name", default="default")
    ap.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    ap.add_argument("--workdir", required=True, help="private working directory (tasks, state, key)")
    ap.add_argument("--public", help="owner: public directory (submissions, leaderboards, king); serve it")
    ap.add_argument("--key", help="owner: X25519 envelope key file (default <workdir>/envelope.key, mode 0600)")
    ap.add_argument("--config")
    ap.add_argument("--dv-root", help="owner: unpacked DeepVariant 1.10.0 rootfs (chroot backend)")
    ap.add_argument("--dv-backend", choices=["chroot", "docker"])
    ap.add_argument("--base-npz", help="owner: base weights (default <workdir>/base.npz, exported on first start)")
    ap.add_argument("--mock", help="use a MockChain JSON file instead of subtensor (allows file:// envelopes)")
    ap.add_argument("--skip-resource-check", action="store_true", help="dev only")
    ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, **({"dv": {k: v for k, v in (("root", a.dv_root), ("backend", a.dv_backend)) if v}}
                                   if (a.dv_root or a.dv_backend) else {}))
    if a.mock:
        from ..chain.mock import MockChain, MockWallet
        chain, wallet = MockChain(a.mock, a.netuid), MockWallet(a.wallet_hotkey)
    else:
        import bittensor as bt
        from ..chain.bittensor_chain import BittensorChain
        chain = BittensorChain(a.netuid, a.network)
        wallet = bt.Wallet(name=a.wallet_name, hotkey=a.wallet_hotkey)
    os.makedirs(a.workdir, exist_ok=True)
    state = State.load(os.path.join(a.workdir, "state.json"))
    if a.role == "follower":
        try:
            if owner_hotkey(chain, cfg) == hotkey_of(wallet):
                print(f"[follower] WARNING: this hotkey is the owner uid {cfg.epoch.owner_uid}: it only copies its own "
                      "weights and evaluates nothing. Start it with --role owner.", flush=True)
        except Exception:  # noqa: BLE001
            pass
        while True:
            follow(chain, cfg, state, wallet)
            if a.once:
                return
            time.sleep(a.poll)

    from ..dv import bundle as B
    from ..dv.runtime import DVRuntime
    from ..privacy.envelope import ValidatorKey
    from ..tasks.source import verify_resources
    if not a.public:
        ap.error("--public is required for --role owner")
    check_dirs(a.workdir, a.public)
    me = hotkey_of(wallet)
    try:
        owner = owner_hotkey(chain, cfg)
        if owner != me:
            print(f"[validator] WARNING: --role owner but this hotkey {me[:16]} is not the owner uid "
                  f"{cfg.epoch.owner_uid} ({owner[:16]}); followers copy the owner uid's weights only", flush=True)
    except Exception:  # noqa: BLE001
        pass
    if not a.skip_resource_check:
        verify_resources(cfg)
    rt = DVRuntime(backend=cfg.dv.backend, root=cfg.dv.root, image=cfg.dv.image, threads=cfg.dv.threads,
                   batch_size=cfg.dv.batch_size, timeout_s=cfg.dv.timeout_s)
    base_npz = a.base_npz or os.path.join(a.workdir, "base.npz")
    if not os.path.exists(base_npz):
        rt.export_base(base_npz)
    base = B.base_weights(base_npz)
    key = ValidatorKey.load_or_create(a.key or os.path.join(a.workdir, "envelope.key"))
    while True:
        step(chain, cfg, state, a.workdir, a.public, wallet, key, base, rt, allow_file=bool(a.mock))
        if a.once:
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
