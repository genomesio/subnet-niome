# Training a submission

The reference miner is `scripts/finetune_dv.py`. It runs inside the same unpacked DeepVariant
image the validators use (`--dv-root`, chroot backend; the docker backend uses the identical
commands).

```bash
python3 scripts/deepvariant/pull_image.py /opt/dv-root 1.10.0          # once, ~2.1 GB
for i in $(seq 0 39); do niome-task --component sv --seed train-$i --out work/train/t$(printf %02d $i) --windows 6; done
python3 scripts/finetune_dv.py examples --dv-root /opt/dv-root         # training-mode make_examples per task
python3 scripts/finetune_dv.py train --steps 200 --lr 1e-4 --batch 8    # -> work/dv_ref/model.npz
python3 scripts/finetune_dv.py pack                                    # -> work/dv_ref/model.dvw (validated)
python3 scripts/benchmark.py work/dv_ref/model.dvw --component sv --tasks 4   # held-out, vs stock DeepVariant
```

The reference recipe trains on the `sv` component (anchored SV candidates). The configured epoch task is
`rd` (standard calling of small variants and SVs on real reads, `ComponentSpec.name`): build training tasks
with `niome-task --component rd --seed train-<i> --out ... --patients 4` (the same generator validators use;
control regions and stress windows are drawn from the seed, so each seed gives new regions; there is no
fixed training list) and label examples from each task's
`private/truth/<pid>.vcf.gz`. Benchmark with `scripts/benchmark.py MODEL --component rd --patients 8`.

## Data

- `train-<i>` seeds never collide with `bench-<i>` or block-hash validator seeds.
- Training examples come from the candidates validators use (`sv`, since protocol v4: the task's
  `private/candidates.vcf.gz`, every planted SV plus hard decoys; `genome/discover.py`).
  `discover.label_candidates` gives each candidate the genotype of the truth SV the scorer would
  match it to (one candidate per SV); every other candidate is labeled 0/0. That labeled VCF is
  `make_examples --mode training --variant_caller vcf_candidate_importer`'s truth inside
  `confident.bed`. Truth SVs without a candidate get no example, because calling mode never shows
  them to the model either.
- Only SV-sized candidates (an ALT with a length difference ≥ 30 bp) are kept. This is the same
  filter validators apply. Forty 6-window tasks give 380 examples (labels hom-ref 61, het 153,
  hom-alt 166). Images are stored in a disk-backed uint8 memmap, so the data set is not limited
  by RAM.

## Optimisation (`dvtools.py finetune`)

- The network is initialised from the base. Every layer up to `train_from` (default `mixed9`)
  stays frozen, and BatchNorm statistics are never updated (`training=False`).
- Training uses SGD with momentum 0.9 and categorical cross-entropy on DeepVariant's own
  preprocessing ((x − 128)/128).
- The output is a full checkpoint: every tensor is written, trained or not.

## Where the headroom is

- More and more varied SV-sized examples: more tasks, more windows, real-data truth sets you hold
  yourself.
- Deeper unfreezing (`--train-from mixed7`, or full) if your host has more memory. A full
  fine-tune at batch 8 was OOM-killed in 1 GB.
- Genotype calibration for het/hom-alt among the 50–300 bp candidates.
- The candidate ceiling is fixed by the protocol: weights cannot create candidates. See
  [benchmark.md](benchmark.md) §4.

## Validation

Before submitting, run `niome-miner validate model.dvw --base base.npz`. A global delta below
1e-4 is rejected as `base-copy`, and any tensor that moved more than 1.0× its base norm is
rejected as `invalid`.

See also the [docs index](README.md).
