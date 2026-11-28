# Training a submission

The reference miner is `scripts/finetune_dv.py`. It runs inside the same unpacked DeepVariant
image the validators use (`--dv-root`, chroot backend; the docker backend uses the identical
commands).

```bash
python3 scripts/deepvariant/pull_image.py /opt/dv-root 1.10.0          # once, ~2.1 GB
for i in $(seq 0 39); do python3 -m niome.genome.task --seed train-$i --out work/train/t$(printf %02d $i) --windows 6; done
python3 scripts/finetune_dv.py examples --dv-root /opt/dv-root         # training-mode make_examples per task
python3 scripts/finetune_dv.py train --steps 200 --lr 1e-4 --batch 8    # -> work/dv_ref/model.npz
python3 scripts/finetune_dv.py pack                                    # -> work/dv_ref/model.dvw (validated)
python3 scripts/benchmark.py work/dv_ref/model.dvw --tasks 4            # held-out, vs stock DeepVariant
```

## Data

- `train-<i>` seeds never collide with `bench-<i>` or block-hash validator seeds.
- `make_examples --mode training` labels candidates against the task's truth VCF inside
  `confident.bed`. Symbolic records (`<INV>`) are dropped from the training truth, because
  DeepVariant labels only explicit alleles.
- Only SV-sized candidates (an ALT with a length difference ≥ 30 bp) are kept. This is the same
  filter validators apply. Forty 6-window tasks give 380 examples (labels hom-ref 61, het 153,
  hom-alt 166). Images are stored in a disk-backed uint8 memmap, so the data set is not limited
  by RAM.

## Validation

Before submitting, run `niome-miner validate model.dvw --base base.npz`. A global delta below
1e-4 is rejected as `base-copy`, and any tensor that moved more than 1.0× its base norm is
rejected as `invalid`.

See also the [docs index](README.md).
