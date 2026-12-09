#!/usr/bin/env python3
"""Reference miner: fine-tune DeepVariant WGS on seeded training tasks and pack a .dvw.

    python3 scripts/finetune_dv.py examples          # training-mode make_examples on work/train/t*
    python3 scripts/finetune_dv.py train             # dvtools finetune -> work/dv_ref/model.npz
    python3 scripts/finetune_dv.py pack              # -> work/dv_ref/model.dvw (validated)

Training tasks come from `niome-task --component sv --seed train-<i>` (any seed: they are not evaluation seeds).
This reference miner trains on the ``sv`` component's anchored candidates only.
Examples come from the same candidates validators use (protocol v4: genome/discover.py SV discovery
imported into make_examples); each candidate is labeled with the genotype of the truth SV the scorer
would match it to, or 0/0. Only SV-sized candidates (>= 30 bp) are used, the same filter validators apply.
"""
import argparse
import glob
import json
import os
import sys

import pysam

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from niome.config import PROTOCOL_VERSION, Config  # noqa: E402
from niome.dv import bundle as B  # noqa: E402
from niome.dv.runtime import DVRuntime  # noqa: E402

OUT = os.path.join(HERE, "work", "dv_ref")   # --out
TRAIN = os.path.join(HERE, "work", "train")              # --train-dir


def explicit_truth(src: str, dst: str) -> str:
    tmp = dst[:-3]
    with pysam.VariantFile(src) as vin, pysam.VariantFile(tmp, "w", header=vin.header) as vout:
        for r in vin:
            if all(not a.startswith("<") for a in (r.alts or ())):
                vout.write(r)
    pysam.tabix_compress(tmp, dst, force=True)
    pysam.tabix_index(dst, preset="vcf", force=True)
    os.remove(tmp)
    return dst


HELD_OUT_PREFIXES = ("bench",)  # seeds scripts/benchmark.py evaluates on: never train on them


def tasks(pattern):
    out = sorted(d for d in glob.glob(os.path.join(TRAIN, pattern)) if os.path.isdir(d))
    for d in out:
        outer = os.path.join(d, "task.json")
        if os.path.exists(outer) and json.load(open(outer)).get("component", "sv") != "sv":
            raise SystemExit(f"{d} is not an sv task (this script trains on sv's anchored candidates)")
        meta = os.path.join(d, "public", "task.json")
        if not os.path.exists(meta):
            raise SystemExit(f"{d} is incomplete (no public/task.json): delete or regenerate it")
        if json.load(open(meta)).get("protocol") != PROTOCOL_VERSION:
            raise SystemExit(f"{d} was built by an older protocol: regenerate it with niome-task "
                             f"(v{PROTOCOL_VERSION} task BAMs differ)")
        seed_txt = os.path.join(d, "private", "seed.txt")
        seed = open(seed_txt).read().strip() if os.path.exists(seed_txt) else ""
        if seed.startswith(HELD_OUT_PREFIXES):
            raise SystemExit(f"{d} has benchmark seed {seed!r}: training on it leaks the evaluation set")
    return out


def ready(rt, dirs):
    return [task_rel(t) for t in dirs if os.path.exists(rt.host(f"{task_rel(t)}/done.json"))]


def task_rel(t):
    return f"tasks/{os.path.basename(TRAIN)}_v{PROTOCOL_VERSION}_{os.path.basename(t)}"


def main():
    global OUT, TRAIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["examples", "train", "pack"])
    ap.add_argument("--tasks", default="t*")
    ap.add_argument("--dv-root", default=os.environ.get("NIOME_DV_ROOT", "/opt/dv-root"))
    ap.add_argument("--backend", default="chroot")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--train-from", default="mixed9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="model.npz", help="pack: weights file in --out to pack (e.g. model.step300.npz)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also save model.step<N>.npz every N steps (learning curves; pack them with --model)")
    ap.add_argument("--val-tasks", default=None,
                    help="glob of prepared work/train tasks to hold out for validation (default: the last --val-n)")
    ap.add_argument("--val-n", type=int, default=2, help="tasks held out when --val-tasks is not given (0 = none)")
    ap.add_argument("--out", default=OUT, help="output dir for base.npz, model.npz, model.dvw and logs")
    ap.add_argument("--train-dir", default=TRAIN, help="directory holding the niome-task training tasks")
    a = ap.parse_args()
    OUT, TRAIN = os.path.abspath(a.out), os.path.abspath(a.train_dir)
    rt = DVRuntime(backend=a.backend, root=a.dv_root)
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, f"{a.phase}.log")
    cfg = Config.load(None)
    if a.phase == "examples":
        rt.stage_reference(cfg.paths.reference)
        for t in tasks(a.tasks):
            name = os.path.basename(task_rel(t))
            truth = os.path.join(t, "private", "truth.vcf.gz")
            if rt.candidates == "dv":  # stock caller labels only explicit alleles
                truth = explicit_truth(truth, os.path.join(OUT, "truth_tmp.vcf.gz"))
            rel = rt.prepare_task(t, name, log=log, truth=truth, confident=os.path.join(t, "private", "confident.bed"))
            print(f"[examples] {name}: {rt.n_examples(rel)} bytes of SV-sized examples", flush=True)
    elif a.phase == "train":
        rels = ready(rt, tasks(a.tasks))
        if a.val_tasks:
            val = ready(rt, tasks(a.val_tasks))
            rels = [r for r in rels if r not in val]
        else:  # hold out the last --val-n tasks (by name) so the reported accuracy is not memorisation
            k = a.val_n if 0 < a.val_n < len(rels) else 0
            val, rels = rels[len(rels) - k:], rels[:len(rels) - k]
        if not rels:
            raise SystemExit(f"no prepared training tasks match {a.tasks!r} (run the examples phase first)")
        print(f"[train] {len(rels)} train tasks, {len(val)} validation tasks: {[os.path.basename(v) for v in val]}",
              flush=True)
        base = os.path.join(OUT, "base.npz")
        if not os.path.exists(base):
            rt.export_base(base, log=log)
        rt.finetune(rels, base, os.path.join(OUT, "model.npz"), steps=a.steps, lr=a.lr, batch=a.batch,
                    seed=a.seed, train_from=a.train_from, val_rels=val, log=log, save_every=a.save_every)
        with open(log) as fh:  # echo the metric lines (the log also holds the Keras model summary)
            for line in fh.read().splitlines()[-15:]:
                if line.startswith("{"):
                    print("   ", line)
        print(f"[train] done -> {OUT}/model.npz", flush=True)
    else:
        base = B.base_weights(os.path.join(OUT, "base.npz"))
        w = B.load_npz_weights(os.path.join(OUT, a.model))
        data = B.pack(w, name="niome-reference-ft", notes=f"{a.train_from}+ fine-tune, steps={a.steps} lr={a.lr}")
        m = B.load(data, base=base)
        dvw = a.model[:-4] + ".dvw"
        with open(os.path.join(OUT, dvw), "wb") as fh:
            fh.write(data)
        print(f"[pack] {dvw} {len(data)} bytes, model hash {m.file_sha256}, tensor digest {m.sha256}, delta {m.stats}")


if __name__ == "__main__":
    main()
