# NIOME — rare-disease structural-variant calling subnet

A Bittensor subnet where miners compete to **fine-tune DeepVariant** for short-read
structural-variant (SV) calling. Models are scored on hidden, freshly generated genomes enriched for
rare-disease loci.

- **Format:** king of the hill in periodic **2–3 day epochs** (14,400 blocks = 2 days by default; single epochs can be lengthened via `EpochSpec.extensions`).
  Every validator scores every entrant, plus stock DeepVariant and the defending king, on the same
  hidden task. A challenger takes the crown only if it beats the king by a 0.05 composite margin
  that holds under a paired window bootstrap. Weights are winner-take-all by default.
- **Submission:** a `.dvw` bundle, which is the full weight set (378 tensors) of DeepVariant
  1.10.0's WGS InceptionV3, fine-tuned. No code, no graph. Validators rebuild the network from the
  pinned DeepVariant image and assign the tensors.
- **Genesis king:** stock DeepVariant, owned by the subnet owner (its share is burned).
- **Privacy:** the weights are sealed to the validators' X25519 keys. The public sees *who*
  submitted (hotkey, commit block, model hash) before scoring and the leaderboard after it. **Only
  the king's weights are ever published.**
- **Tasks:** generated locally by every validator from a post-close block hash (default), or
  generated privately by the owner. In that case the owner commits the tarball digest on chain
  before close and releases it sealed to the validators after the seed block.
- **Validator keys:** each validator serves `<public>/validator_key.json`. Miners seal to the keys
  they fetch with `niome-miner seal --key-source URL` (or `NIOME_KEY_SOURCES`).

## Documentation

Start at [docs/README.md](docs/README.md): [benchmark](docs/benchmark.md) (task generation, scoring, measured
results), [model](docs/model.md) (bundle format, layers, features, postprocess), [training](docs/training.md),
[validation](docs/validation.md) (intake, both tracks, weights, parameters), plus [miner](docs/miner.md),
[validator](docs/validator.md), [scoring](docs/scoring.md), [tools](docs/tools.md) (every command and flag,
minimap2/DeepVariant setup, env vars) and [design](docs/design.md).

## Layout

```
niome/
  config.py           protocol v4: TaskSpec, MatchParams, ScoreWeights, EpochSpec, DVSpec, resource pins
  dv/                 bundle.py (.dvw pack/validate, canonical digest, delta stats + sketch), runtime.py (chroot/docker
                      DeepVariant: make_examples once, call_variants + postprocess per model), base_spec.json,
                      tools/dvtools.py (runs inside the image: export-base, npz2ckpt, filter, finetune)
  genome/             hidden-task generator (windows, SV planter, read simulator, pinned minimap2 alignment,
                      split-read merging) and SV candidate discovery (discover.py)
  tasks/              source.py (seed task, resource/minimap2 pinning, task digest)
  scoring/            in-repo truvari-bench-equivalent matcher, stratified counts, composite, bootstrap
  privacy/envelope.py binary chunked ChaCha20-Poly1305 + X25519 envelopes, pinned-IP hardened fetch with retries
  chain/              Submission codec, MockChain (history), BittensorChain (at-block reads)
  validator/          intake, evaluate, king (decision, hotkey weights), epoch, publish, state, schedule, neuron
  miner/submit.py     niome-miner export-base | pack | validate | eval | seal | submit | status
scripts/
  finetune_dv.py      reference miner: training examples -> frozen-backbone fine-tune -> model.dvw
  benchmark.py        held-out benchmark of .dvw models vs stock DeepVariant, per-stratum, paired bootstrap
  run_local_epoch.py  two epochs on a MockChain with real DeepVariant and adversarial miners
  deepvariant/        pull_image.py (unpacked DeepVariant 1.10.0 rootfs, no Docker), run_bench.sh
  build_resources.py  resources/ (Mendelian genes, ClinVar SVs) + reference cache
docs/                 README.md (index), benchmark.md, model.md, training.md, validation.md,
                      design.md, miner.md, validator.md, scoring.md, tools.md
tests/                pytest suite (fake DeepVariant runtime; no TensorFlow needed)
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