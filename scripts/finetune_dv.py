#!/usr/bin/env python3
"""Reference miner: fine-tune DeepVariant WGS on seeded training tasks and pack a .dvw.

    python3 scripts/finetune_dv.py examples          # training-mode make_examples on work/train/t*
    python3 scripts/finetune_dv.py train             # dvtools finetune -> work/dv_ref/model.npz
    python3 scripts/finetune_dv.py pack              # -> work/dv_ref/model.dvw (validated)

Training tasks come from `niome-task --seed train-<i>` (any seed: they are not evaluation seeds).
Symbolic records (<INV> etc.) are dropped from the training truth because make_examples labels only
explicit alleles. Only SV-sized candidates (>= 30 bp) are used, the same filter validators apply.
"""
import argparse
import glob
import os
import sys

import pysam

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from niome.config import Config  # noqa: E402
from niome.dv import bundle as B  # noqa: E402
from niome.dv.runtime import DVRuntime  # noqa: E402

OUT = os.path.join(HERE, "work", "dv_ref")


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


def tasks(pattern):
    return sorted(d for d in glob.glob(os.path.join(HERE, "work", "train", pattern)) if os.path.isdir(d))


def main():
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
    a = ap.parse_args()
    rt = DVRuntime(backend=a.backend, root=a.dv_root)
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, f"{a.phase}.log")
    cfg = Config.load(None)
    if a.phase == "examples":
        rt.stage_reference(cfg.paths.reference)
        for t in tasks(a.tasks):
            name = "train_" + os.path.basename(t)
            truth = explicit_truth(os.path.join(t, "private", "truth.vcf.gz"), os.path.join(OUT, "truth_tmp.vcf.gz"))
            rel = rt.prepare_task(t, name, log=log, truth=truth, confident=os.path.join(t, "private", "confident.bed"))
            print(f"[examples] {name}: {rt.n_examples(rel)} bytes of SV-sized examples", flush=True)
    elif a.phase == "train":
        rels = [f"tasks/train_{os.path.basename(t)}" for t in tasks(a.tasks)
                if os.path.exists(rt.host(f"tasks/train_{os.path.basename(t)}/done.json"))]
        print(f"[train] {len(rels)} tasks", flush=True)
        base = os.path.join(OUT, "base.npz")
        if not os.path.exists(base):
            rt.export_base(base, log=log)
        rt.finetune(rels, base, os.path.join(OUT, "model.npz"), steps=a.steps, lr=a.lr, batch=a.batch,
                    seed=a.seed, train_from=a.train_from, log=log)
        print("[train] done -> work/dv_ref/model.npz", flush=True)
    else:
        base = B.base_weights(os.path.join(OUT, "base.npz"))
        w = B.load_npz_weights(os.path.join(OUT, "model.npz"))
        data = B.pack(w, name="niome-reference-ft", notes=f"mixed9+ fine-tune, steps={a.steps} lr={a.lr}")
        m = B.load(data, base=base)
        with open(os.path.join(OUT, "model.dvw"), "wb") as fh:
            fh.write(data)
        print(f"[pack] model.dvw {len(data)} bytes, model hash {m.file_sha256}, delta {m.stats}")


if __name__ == "__main__":
    main()
