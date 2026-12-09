# NIOME — rare-disease variant calling subnet

A Bittensor subnet where miners compete to **fine-tune DeepVariant** for short-read rare-disease
variant calling. Models are scored on hidden tasks built fresh each epoch by a **task component**: by
default `rd` (a rare-disease panel on real 1000 Genomes reads with planted pathogenic alleles and
hard-context stress sites); `sv` (simulated structural variants) is the other.

- **Format:** king of the hill in periodic **2–3 day epochs** (14,400 blocks = 2 days by default; single epochs can be lengthened via `EpochSpec.extensions`).
  The owner's validator scores every entrant, plus stock DeepVariant and the defending king, on the
  same hidden task; every other validator copies the owner's weights. A challenger takes the crown only
  if it beats the king by a 0.05 composite margin that holds under a paired bootstrap over the task's
  units (patients for `rd`). Weights are winner-take-all by default.
- **Submission:** a `.dvw` bundle, which is the full weight set (378 tensors) of DeepVariant
  1.10.0's WGS InceptionV3, fine-tuned. No code, no graph. Validators rebuild the network from the
  pinned DeepVariant image and assign the tensors.
- **Genesis king:** stock DeepVariant, owned by the subnet owner (its share is burned).
- **Privacy:** the weights are sealed to the validators' X25519 keys. The public sees *who*
  submitted (hotkey, commit block, model hash) before scoring and the leaderboard after it. **Only
  the king's weights are ever published.**
- **Tasks:** built by the owner's validator from a post-close block hash; the task digest is published
  with the leaderboard. Followers build nothing.
- **Validator key:** the owner's validator serves `<public>/validator_key.json`. Miners seal to it
  with `niome-miner seal --key-source URL` (or `NIOME_KEY_SOURCES`).

## Documentation

Start at [docs/README.md](docs/README.md): [benchmark](docs/benchmark.md) (task generation, scoring, measured
results), [model](docs/model.md) (bundle format, layers, features, postprocess), [training](docs/training.md),
[validation](docs/validation.md) (intake, both tracks, weights, parameters), plus [miner](docs/miner.md),
[validator](docs/validator.md), [scoring](docs/scoring.md), [tools](docs/tools.md) (every command and flag,
minimap2/DeepVariant setup, env vars) and [design](docs/design.md).

## Layout

```
niome/
  config.py           protocol v6: ComponentSpec, EpochSpec, FeeSpec, DVSpec, resource pins
  dv/                 bundle.py (.dvw pack/validate, canonical digest, delta stats + sketch), runtime.py (chroot/docker
                      DeepVariant: make_examples once, call_variants + postprocess per model), base_spec.json,
                      tools/dvtools.py (runs inside the image: export-base, npz2ckpt, filter, finetune)
  components/         task components (contract: SKILL.md, base.py; registry; conformance.py; cli.py = niome-task,
                      niome-score)
    sv/               simulated SVs: genome/ (windows, planter, reads, minimap2, split-read merging, discover.py),
                      scoring/ (truvari-equivalent matcher, strata, composite), spec.py (TaskSpec, MatchParams, ...)
    rd/               rare-disease panel on real 1000 Genomes reads (from uc04sim): stress, design, render
                      (haplotype planter, minimap2 sr), qc, evaluate, prepare (pinned bundle)
  tasks/              source.py (build/reuse the epoch's task, task digest)
  resources.py        sha256 / minimap2 pin checks shared by components
  privacy/envelope.py binary chunked ChaCha20-Poly1305 + X25519 envelopes, pinned-IP hardened fetch with retries
  chain/              Submission codec, MockChain (history), BittensorChain (at-block reads)
  validator/          intake, evaluate, king (decision, hotkey weights), epoch, publish, state, schedule,
                      neuron (--role owner evaluates; followers copy the owner's weights)
  miner/submit.py     niome-miner export-base | pack | validate | eval | seal | submit | status
scripts/
  finetune_dv.py      reference miner: training examples -> frozen-backbone fine-tune -> model.dvw
  benchmark.py        held-out benchmark of .dvw models vs stock DeepVariant, per-stratum, paired bootstrap
  run_local_epoch.py  two epochs on a MockChain with real DeepVariant and adversarial miners
  deepvariant/        pull_image.py (unpacked DeepVariant 1.10.0 rootfs, no Docker), run_bench.sh
  build_resources.py  resources/ (Mendelian genes, ClinVar SVs) + reference cache
docs/                 README.md (index), benchmark.md, model.md, training.md, validation.md,
                      design.md, miner.md, validator.md, scoring.md, tools.md
tests/                pytest suite (commitments, follower weights, rd design/planting/scoring; no DeepVariant needed)
```

## Quick start

```bash
pip install -e '.[dev,chain]'
python3 scripts/build_resources.py
python3 scripts/deepvariant/pull_image.py /opt/dv-root 1.10.0     # ~2.1 GB, needed for real runs
python3 -m pytest -q
export NIOME_DV_ROOT=/opt/dv-root
python3 scripts/run_local_epoch.py --fresh                        # ~7 min, prints LOCAL_EPOCH_OK
```