#!/usr/bin/env python3
"""Full local competition on a MockChain with real DeepVariant and private fine-tuned weights.

    python3 scripts/run_local_epoch.py --workdir work/local --windows 6 --fresh \
        --model work/dv_ref/model.dvw --base-npz work/dv_ref/base.npz --dv-root /agent/dv-root
    python3 scripts/run_local_epoch.py --component rd --patients 4 --fresh     # the rare-disease task

Validators: ``owner`` (uid 0, EpochSpec.owner_uid) runs the epochs and sets weights; ``follower`` copies the
owner's on-chain row (validator/neuron.py follow). ``validator_b`` only holds a key nobody should seal to.

Epoch 0 (genesis king = stock DeepVariant):
  alice  reference fine-tune (scripts/finetune_dv.py)       -> should dethrone base
  bob    short 10-step fine-tune (optional, --weak)          -> scored, runner-up only if it beats base
  carl   stock DeepVariant weights re-submitted              -> base-copy / duplicate, not run
  nan    alice's weights with a NaN                          -> invalid
  wrongk sealed only to another validator                    -> no-key
  liar   commitment hash != envelope                         -> hash
Epoch 1 (alice defends from her published .dvw):
  mallory  alice + 1e-5 noise (re-perturbation)              -> near-copy, or copy-output once scored
           (the noise gives sketch cosine ~0.987 against alice, just under copy_cosine 0.99)
  trudy    exact copy of alice                               -> duplicate (the king keeps priority)
Checks: the submissions list is public before scoring, only the king's .dvw is public, every entrant has
a public row, no private weights or envelopes outlive the epoch, the owner's weights are set on the mock chain
and the follower ends with the same weight vector. The reference model is an SV fine-tune: with ``--component
rd`` it is not expected to dethrone stock DeepVariant, so the king and copy checks then follow whoever is king.
Prints LOCAL_EPOCH_OK when every check holds.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from niome.chain.base import Submission  # noqa: E402
from niome.chain.mock import MockChain, MockWallet  # noqa: E402
from niome.config import Config  # noqa: E402
from niome.dv import bundle as B  # noqa: E402
from niome.dv.runtime import DVRuntime  # noqa: E402
from niome.privacy.envelope import ValidatorKey, seal  # noqa: E402
from niome.validator.epoch import run_epoch  # noqa: E402
from niome.validator.intake import publish_key, validator_keys  # noqa: E402
from niome.validator.king import BASE_HOTKEY  # noqa: E402
from niome.validator.neuron import follow, set_weights  # noqa: E402
from niome.validator.schedule import Schedule  # noqa: E402
from niome.validator.state import State  # noqa: E402


def with_nan(data: bytes) -> bytes:
    """Re-pack a .dvw with one NaN, bypassing pack() (which would not stop it either)."""
    zin = zipfile.ZipFile(io.BytesIO(data))
    inner = zipfile.ZipFile(io.BytesIO(zin.read("weights.npz")))
    out_inner = io.BytesIO()
    with zipfile.ZipFile(out_inner, "w") as zo:
        for n in inner.namelist():
            raw = inner.read(n)
            if n == "classification/bias.npy":
                a = np.lib.format.read_array(io.BytesIO(raw)).copy()
                a[0] = np.nan
                f = io.BytesIO()
                np.lib.format.write_array(f, a)
                raw = f.getvalue()
            zo.writestr(n, raw)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("manifest.json", zin.read("manifest.json"))
        z.writestr("weights.npz", out_inner.getvalue())
    return out.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=os.path.join(HERE, "work", "local"))
    ap.add_argument("--component", default="sv", choices=["sv", "rd"])
    ap.add_argument("--windows", type=int, default=6, help="sv: windows per task")
    ap.add_argument("--patients", type=int, default=4, help="rd: patients per task")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--model", default=os.path.join(HERE, "work", "dv_ref", "model.dvw"))
    ap.add_argument("--weak", default="", help="optional second (weaker) fine-tune as .npz")
    ap.add_argument("--base-npz", default=os.path.join(HERE, "work", "dv_ref", "base.npz"))
    ap.add_argument("--dv-root", default=os.environ.get("NIOME_DV_ROOT", "/agent/dv-root"))
    a = ap.parse_args()
    if a.fresh:
        shutil.rmtree(a.workdir, ignore_errors=True)
    os.makedirs(a.workdir, exist_ok=True)
    params = {"task": {"n_windows": a.windows}} if a.component == "sv" else {"design": {"n_patients": a.patients}}
    cfg = Config.load(None, component={"name": a.component, "params": params},
                      epoch={"genesis_block": 0, "epoch_blocks": 100, "submission_close_offset": 90,
                             "seed_delay_blocks": 2, "bootstrap_reps": 1000, "owner_uid": 0},
                      fee={"address": ""},           # fee intake is not what this run tests
                      dv={"root": a.dv_root})
    rt = DVRuntime(backend="chroot", root=a.dv_root)
    sched = Schedule(cfg.epoch)
    base = B.base_weights(a.base_npz)
    chain = MockChain(os.path.join(a.workdir, "chain.json"))
    envdir = os.path.join(a.workdir, "envelopes")          # stands in for miners' own hosting
    public, private = os.path.join(a.workdir, "public"), os.path.join(a.workdir, "validator")
    os.makedirs(envdir, exist_ok=True)
    vk, fk, other_v = "owner", "follower", "validator_b"
    chain.register(vk, validator=True, stake=1000)       # uid 0 = EpochSpec.owner_uid: the only evaluator
    chain.register(fk, validator=True, stake=500)        # copies the owner's weights, advertises no key
    chain.register(other_v, validator=True, stake=10)
    key = ValidatorKey.load_or_create(os.path.join(private, "envelope.key"))
    other_key = ValidatorKey.generate()
    publish_key(public, key, vk)
    key_sources = ["file://" + os.path.join(public, "validator_key.json")]      # only the owner advertises
    for n in ("alice", "bob", "carl", "nan", "wrongk", "liar", "mallory", "trudy"):
        chain.register(n)
    state = State.load(os.path.join(private, "state.json"))

    with open(a.model, "rb") as fh:
        alice_dvw = fh.read()
    alice = B.load(alice_dvw, base=base)
    print(f"alice model {alice.sha256[:16]} delta {alice.stats['global_rel']:.4f}")

    def submit(hk, data, epoch, keys=None, lie=False):
        model = hashlib.sha256(data).hexdigest() if not hk == "nan" else alice.file_sha256
        env = seal(data, hk, epoch, model, keys or validator_keys(chain, sources=key_sources, allow_file=True))
        p = os.path.join(envdir, f"{hk}_{epoch}.env")
        with open(p, "wb") as fh:
            fh.write(env)
        sub = Submission(epoch, model, ("0" * 64) if lie else hashlib.sha256(env).hexdigest(), "file://" + p)
        chain.commit(MockWallet(hk), sub.encode())

    # ---- epoch 0
    chain.set_block(5)
    submit("alice", alice_dvw, 0)
    if a.weak:
        submit("bob", B.pack(B.load_npz_weights(a.weak), "weak"), 0)
    submit("carl", B.pack(base, "stock"), 0)
    submit("nan", with_nan(alice_dvw), 0)
    submit("wrongk", alice_dvw, 0, keys={other_v: other_key.public})
    submit("liar", alice_dvw, 0, lie=True)
    chain.set_block(sched.seed_block(0) + 1)
    d0 = run_epoch(chain, cfg, state, 0, private, key, vk, public, base, rt, allow_file=True)
    rows0 = {r["hotkey"]: r for r in d0["leaderboard"]}
    print("\n=== epoch 0")
    for r in d0["leaderboard"]:
        print(f"  {r['rank']:2d} {r['hotkey']:28s} {r['status']:11s} {r['score_pct']:6.2f}%")
    print(f"  decision {json.dumps(d0['decision'], default=float)}  weights {d0['weights']}")

    # ---- epoch 1: copies of the published king
    chain.set_block(sched.start(1) + 5)
    noisy = {k: v + np.random.default_rng(1).normal(0, 1e-5, v.shape).astype(np.float32)
             for k, v in alice.weights.items()}
    submit("mallory", B.pack(noisy, "mine"), 1)
    submit("trudy", alice_dvw, 1)
    chain.set_block(sched.seed_block(1) + 1)
    d1 = run_epoch(chain, cfg, state, 1, private, key, vk, public, base, rt, allow_file=True)
    rows1 = {r["hotkey"]: r for r in d1["leaderboard"]}
    print("\n=== epoch 1")
    for r in d1["leaderboard"]:
        print(f"  {r['rank']:2d} {r['hotkey']:28s} {r['status']:11s} {r['score_pct']:6.2f}%")
    set_weights(chain, MockWallet(vk), state, cfg)
    chain.advance(1)
    follow(chain, cfg, State.load(os.path.join(a.workdir, "follower_state.json")), MockWallet(fk))

    kd = os.path.join(public, "kings")
    kings = sorted(os.listdir(kd)) if os.path.isdir(kd) else []
    subs0 = json.load(open(os.path.join(public, "submissions", "epoch_0.json")))
    leftovers = [f for root, _, fs in os.walk(a.workdir) for f in fs
                 if f.endswith(".npz") and "validator" in root] + \
                [f for root, _, fs in os.walk(public) for f in fs
                 if f.endswith(".env") or (f.endswith(".npz") and not root.endswith("kings"))]
    w, fw = chain.weights(vk), chain.weights(fk)
    alice_uid = next(n.uid for n in chain.neurons() if n.hotkey == "alice")
    alice_king = d0["dethroned"] and d0["king"]["hotkey"] == "alice"
    checks = {
        "base is the reference row": rows0[BASE_HOTKEY]["base"] and rows0[BASE_HOTKEY]["status"] == "ok",
        "stock re-upload rejected": rows0["carl"]["status"] in ("duplicate", "base-copy"),
        "NaN weights rejected": rows0["nan"]["status"] in ("invalid", "hash"),
        "wrong recipient rejected": rows0["wrongk"]["status"] == "no-key",
        "hash lie rejected": rows0["liar"]["status"] == "hash",
        "alice scored": rows0["alice"]["status"] == "ok",
        "submissions list public": {s["hotkey"] for s in subs0["submissions"]} >= {"alice", "carl", "nan", "wrongk"},
        "task digest published": all(d["task"].get("digest") and d["task"].get("component") == a.component
                                     for d in (d0, d1)),
        "no private weights left": not leftovers,
        "owner weights set": w is not None and (abs(dict(zip(w["uids"], w["weights"])).get(alice_uid, 0)
                                                    - cfg.epoch.king_share) < 1e-6 if alice_king
                                                else dict(zip(w["uids"], w["weights"])) == {0: 1.0}),
        "follower copies the owner": fw is not None and
        {u: round(x, 9) for u, x in zip(fw["uids"], fw["weights"])} ==
        {u: round(x, 9) for u, x in zip(w["uids"], w["weights"])},
    }
    if a.component == "sv":
        checks["alice dethrones base DeepVariant"] = alice_king
    if alice_king:
        checks.update({
            "alice defends epoch 1": not d1["dethroned"] and d1["king"]["hotkey"] == "alice",
            "re-perturbed copy rejected": rows1["mallory"]["status"] in ("near-copy", "copy-output"),
            "exact copy rejected": rows1["trudy"]["status"] == "duplicate",
            "only the king is public": kings == sorted([alice.file_sha256 + ".npz", "index.json"]),
            "published king verifies": B.canonical_digest(B.load_npz_weights(
                os.path.join(public, "kings", alice.file_sha256 + ".npz"))) == alice.sha256,
        })
    else:
        checks["no king published"] = kings in ([], ["index.json"]) or all(
            k == "index.json" or k[:-4] == d1["king"]["model"] for k in kings)
    print()
    for k, v in checks.items():
        print(f"  [{'x' if v else ' '}] {k}")
    if all(checks.values()):
        print("\nLOCAL_EPOCH_OK")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
