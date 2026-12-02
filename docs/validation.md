# Validation

This page covers how a submission goes from an on-chain commitment to a score (Part A), how an
epoch decides the king and sets weights (Part B), and every parameter (Part C). Given the chain
state, everything is deterministic, so honest validators agree.

## Part A: from commitment to score

### A.1 Commitment and envelope

Through block `9,637,000`, re-commits are allowed and the latest write in the submission window is used.
Starting at block `9,637,001`, only the first successful write is used and later writes cannot replace
it. In a window crossing the cutoff, the latest pre-cutoff write wins if one exists; otherwise the
first post-cutoff write wins. `niome-miner submit` follows the same rule. Bittensor validators search
historical last-write snapshots and read the selected write's event and extrinsic, so the RPC endpoint
must retain historical state and event data.

```
<COMMIT_PREFIX>|<epoch>|<model hash>|<envelope sha256>|<envelope url>[|<payment block>-<extrinsic index>]
```

- `epoch`: ASCII digits only, the epoch whose submission window is open.
- `model hash`: the sha256 of the `.dvw` file (see [model.md](model.md)).
- `envelope`: binary v2 (`privacy/envelope.py`), ChaCha20-Poly1305 in 1 MiB STREAM chunks under
  a random content key. The key is wrapped for every permitted validator's X25519 key (published
  by each validator as `<public>/validator_key.json`, `{"hotkey", "key": "svsk1|x25519|<hex>"}`;
  miners fetch them via `--key-source` / `NIOME_KEY_SOURCES`). The AAD binds the hotkey, the epoch
  and the model hash.
- `payment` (optional; required once the fee applies): the submission-fee transfer, see A.1a.

Commitments and neurons are read as of `close − 1`, so every validator sees the same entrants regardless
of when it polls. A selected commitment counts for epoch `e` iff its commit block is in
`[close(e − 1), close(e))`, i.e. `Schedule.accepts`, and its `epoch` field is `e`. A missing commit
block is never defaulted to 0.

### A.1a Submission fee (`validator/fees.py`, `FeeSpec`)

When `fee.address` is set (from `fee.from_epoch` on), an entry of epoch `e` is evaluated only if its
`payment` names an extrinsic that

- was included in a block at or before the commit block (any earlier epoch counts),
- emitted `Balances.Transfer` event(s) to `fee.address` totalling at least `fee.amount_rao`
  (0.2 TAO), sent by the hotkey's owner coldkey (or by the hotkey itself),
- was not used up by an earlier epoch (`state.spent_payments`, published as `payments.json`), and
- is not already claimed by an earlier-committed entrant of `e` (`fee-reused` for both).

The selected commitment must reference a valid payment. Legacy re-commits may reuse the same payment;
only the selected entry can claim it. A payment is used up only when it backs an entry at an epoch's
close: when the epoch completes, its claims are added to `state.spent_payments` (never pruned)
and `payments.json`, and listed as `payments_used` in the epoch board. A payment that backed nothing
(paid in epoch 1, never committed, or the commitment failed its fee checks) stays valid for later
epochs. An epoch that fails and is retried spends nothing until it completes. Entries that fail are marked `unpaid` / `fee-reused` and are never fetched. A chain
read error fails the epoch attempt (retried), so an RPC outage never rejects a paid miner. Miners pay
with `niome-miner pay` (prints the reference) or `niome-miner submit --pay`.

### A.2 Intake (`validator/intake.py`)

Every step is wrapped, so malformed input from one entry cannot stall the epoch.

| step | failure status |
|---|---|
| decode commitment (strict digits, lowercase hex, http(s) URL, ≤ 512 B) | ignored |
| download to a file: DNS resolved once and every address must be public (no loopback, private, link-local, metadata, NAT64 `64:ff9b::/96`, 6to4, Teredo); the connection is pinned to the vetted IP (no rebinding); no redirects; size cap while streaming; hard overall deadline enforced on every read; 3 retries on transient errors | `fetch` |
| sha256(envelope) = committed | `hash` |
| this validator is a recipient | `no-key` |
| decrypt to a 0600 file; binding = (hotkey, epoch, model hash); truncation, trailing bytes or a reordered chunk → fail | `decrypt` |
| `.dvw` validation ([model.md](model.md)) | `invalid` |
| sha256(.dvw) = committed model hash | `hash` |
| copy checks: `base-copy`, `near-copy` (delta sketch vs king and recent kings) | `base-copy`, `near-copy` |
| dedupe: same tensor digest (king > base > earliest first-seen) | `duplicate` |

The submissions list (hotkey, uid, commit block, model hash, status) is published at
`public/submissions/epoch_<e>.json` **before** scoring. Weights are never published unless the
model becomes king.

### A.3 Evaluation (`validator/evaluate.py`, `dv/runtime.py`)

1. The task comes from `tasks/source.get_task`: either a local build from the seed, or the
   owner's committed task (Part B.2).
2. Candidates are built **once** per task. Protocol v4 (`DVSpec.candidates = "anchored"`, the
   default) uses the task's own `private/candidates.vcf.gz`: every planted SV as an exact allele
   plus hard decoys ([benchmark.md](benchmark.md) §1.5). `make_examples --variant_caller
   vcf_candidate_importer` turns them into pileup examples, with calling-mode flags and
   `regions.bed`. The examples are filtered to SV-sized sites: an ALT that changes the length by
   ≥ `MatchParams.sizefilt` (30 bp), or an explicit inversion. Whole sites are kept, so
   multi-allelic genotyping is unchanged.

   Two other candidate sources exist, and choosing either is a protocol change:
   - `"discover"`: `genome/discover.py` proposes SV candidates from the public BAM and the
     reference only (CIGAR indels, split reads, and local assembly at clipped breakpoints,
     [benchmark.md](benchmark.md) §1.4), and `make_examples` imports them.
   - `"dv"`: restores the stock DeepVariant caller.
3. For each model (base, defending king, valid challengers):
   - `dvtools npz2ckpt` rebuilds DeepVariant's InceptionV3 and assigns the weights.
   - `call_variants` runs with `--batch_size 32`, `TF_USE_LEGACY_KERAS=1`,
     `TF_ENABLE_ONEDNN_OPTS=0` and fixed threads.
   - `postprocess_variants` writes the VCF.
   - An empty candidate set gives a header-only VCF.
4. Scoring uses `scoring.metrics.evaluate`: truvari-equivalent matching, per-window,
   per-stratum counts ([scoring.md](scoring.md)).
5. Identical scored output to a higher-priority model gives `copy-output`. A challenger with no
   calls in the scored regions gives `empty`. A DeepVariant failure gives `run`.

A model takes about a minute: about 30 s for `call_variants` on a 24-window task, plus about
85 s once per task for the shared `make_examples`.

## Part B: the epoch

### B.1 Schedule (`validator/schedule.py`)

```
epoch e:   [start(e), start(e) + blocks(e))           14,400 blocks = 2 days (21,600 = 3 days)
close(e) = start(e) + close_offset(e)                 10,800: commitments at/after close roll to e+1
seed(e)  = close(e) + seed_delay_blocks                local task seed = H(block_hash(seed), e, protocol)
```

A single epoch can be lengthened with `EpochSpec.extensions`, a list of
`[epoch, extra_submission_blocks, extra_eval_blocks]`:

```
close(e) = start(e) + submission_close_offset + extra_submission(e)
end(e)   = start(e) + epoch_blocks + extra_submission(e) + extra_eval(e)
start(e) = genesis + e * epoch_blocks + sum over k < e of (extra_submission(k) + extra_eval(k))
```

Earlier epochs never move. An extension may target the current epoch, but it must not move a boundary
that has already passed: extra submission blocks need `close(e)` still ahead, extra eval blocks need
`end(e)` still ahead. Each poll the validator merges the configured extensions into the set locked in
`state.json` (`extensions`), taking a change only if that holds; otherwise it logs a warning and keeps the
locked value. So a later config that drops or edits an extension cannot rewrite a finished epoch. A
state file from before this feature (only epoch 0 recorded) starts with an empty locked set, and a brand-new
validator takes the config as is.

Each epoch's window (`start/close/seed/end_block`, `epoch_blocks`, `extra_*`) is stored under
`schedule` in `state.json` → `epochs`, `periodic/epoch_<e>.json` and `submissions/epoch_<e>.json`
(missing for epochs evaluated before this change). `<public>/schedule.json` is rewritten each poll
with the parameters, the locked extensions and the current/next windows. Miners pass its URL as
`--schedule-source` (or `NIOME_SCHEDULE_SOURCE`) so they seal for the right epoch.

Validators evaluate epoch `e` once `seed(e)` exists. This is the only format: the v2 realtime
FIFO queue was removed (it is still in git history, `af9b24a`).

### B.2 Task source (`tasks/source.py`)

- **Task source** : every validator builds the task from the public seed. Resources are pinned
  by sha256, minimap2 is pinned to 2.28-r1209, and alignment uses windows mode.

### B.3 Decision (`validator/king.py`)

- **Genesis king** = stock DeepVariant (`base:deepvariant-1.10.0-wgs`), owned by the owner uid.
- **Base** is evaluated every epoch as a reference row (`vs_base_pct` on the leaderboard).
- **Defending king** re-runs from its own published weights (`public/kings/<hash>.npz`, fully
  re-validated and checked against the tensor digest on load; legacy kings: `<hash>.dvw`). If that bundle is missing or corrupt, or the king's hotkey is deregistered, the king
  is invalid. A king that also resubmits is just another challenger, and its resubmission cannot
  weaken its defence.
- The best valid challenger (ties: the defending king first, then the earliest first-seen) takes
  the crown iff
  `composite(challenger) − composite(king) ≥ margin` **and** the 2.5% quantile of a paired
  window bootstrap (`bootstrap_reps`, RNG seeded from the task seed) is > 0.
- An invalid king loses to the best valid challenger. If there is none, base reclaims the crown.
- Only the new king's weights are published (`publish_king`). Nothing else ever leaves the
  validator.

### B.4 Weights (`king.hotkey_weights`, `king.to_uid_vector`)

Weights are computed **by hotkey** and mapped to uids only when they are set, so a uid recycled
to a new hotkey earns nothing.

- King: `king_share` (default 1.0 = winner-take-all; e.g. 0.70 leaves 30% for runners-up).
- Runners-up: up to `max_runners_up`, with geometric `runner_up_decay`, **only if their score is
  above base DeepVariant's** on this task.
- Everything unassigned, and everything while the king is base, is burned to the owner. A hotkey
  that has deregistered by weight-setting time is mapped to the owner uid.
- Weights are re-asserted every `weights_interval_blocks`. A failed epoch keeps the previous
  weights.

### B.5 Robustness (`validator/neuron.py`)

- Every chain call is guarded. An RPC error skips the poll and never kills the loop.
- An epoch that raises counts one attempt; after `max_attempts` (3) it is skipped and weights
  stay.
- `--workdir` and `--public` must not overlap.
- State writes are atomic (fsync and rename) and bounded: the last `keep_epochs` summaries are
  kept, and first-seen records are pruned.
- Private material (decrypted weights, envelopes, per-model VCFs, DeepVariant work dirs) is deleted
  at the end of every epoch.

## Part C: parameters

| `EpochSpec` field | default | meaning |
|---|---|---|
| `genesis_block` | 9,608,000 | block where epoch 0 starts |
| `epoch_blocks` | 14,400 | epoch length (2 days at 12 s; 21,600 = 3 days) |
| `block_time_s` | 12.0 | block time used for countdowns |
| `weights_interval_blocks` | 360 | weight re-assert cadence |
| `submission_close_offset` | 10,800 | commitments after this offset roll to the next epoch (12 h before the end) |
| `recommit_until_block` | 9,637,000 | latest write is used through this block; first write is used afterward |
| `seed_delay_blocks` | 10 | seed block = close + delay |
| `extensions` | `()` | `[epoch, extra_submission_blocks, extra_eval_blocks]` per-epoch lengthening, see B.1 |
| `margin` | 0.05 | composite margin to dethrone |
| `bootstrap_reps` | 1,000 | bootstrap resamples |
| `bootstrap_alpha` | 0.05 | two-sided CI level |
| `king_share` | 1.0 | king's share (1.0 = winner-take-all) |
| `runner_up_decay` | 0.5 | geometric decay of runner-up shares |
| `max_runners_up` | 0 | paid runners-up (each must beat base) |
| `owner_uid` | 119 | burn target and genesis-king owner |
| `threads` | 8 | host threads (scoring) |
| `copy_cosine` | 0.99 | delta-sketch cosine that marks a near-copy |
| `min_delta` | 1e-4 | global relative delta below which a model is a base copy |
| `max_attempts` | 3 | tries per epoch before it is skipped |
| `recent_kings` | 8 | past kings used for near-copy checks |
| `keep_epochs` | 30 | epoch summaries kept in state |

| `FeeSpec` field | default | meaning |
|---|---|---|
| `address` | `""` | fee wallet ss58; empty disables the fee |
| `amount_rao` | 200,000,000 | fee per evaluated entry (0.2 TAO) |
| `from_epoch` | 0 | first epoch the fee is enforced |

| `DVSpec` field | default | meaning |
|---|---|---|
| `backend` | chroot | `chroot` (unpacked image rootfs) or `docker` |
| `root` | `$NIOME_DV_ROOT` or `/opt/dv-root` | chroot rootfs |
| `image` | `google/deepvariant:1.10.0@sha256:962e…ecbe6` | pinned image (docker backend) |
| `batch_size` | 32 | `call_variants` batch (1,024 is OOM-killed in 1 GB) |
| `min_len` | 30 | SV-sized candidate filter |
| `candidates` | `anchored` | candidate source: `anchored` (v4: the task's truth + decoy candidates), `discover` (`genome/discover.py`, imported into `make_examples`) or `dv` (stock caller) |
| `postprocess` | `argmax` | v4: each candidate's genotype is the model's most likely one, written by `dvtools cvo2vcf`; `dv` runs `postprocess_variants`, which forces `./.` wherever DeepVariant counted no reads for the allele (AD = 0, e.g. long insertions) whatever the model predicts |
| `threads` | 1 | TF intra-op threads |
| `timeout_s` | 3,600 | per DeepVariant command |

`MatchParams` and `ScoreWeights` are documented in [benchmark.md](benchmark.md).
Changing any of them, the pinned resources, minimap2, or the DeepVariant image is a protocol change
and must bump `PROTOCOL_VERSION` (now 3). Any spec can be overridden with `--config cfg.json`
(e.g. `{"epoch": {"extensions": [[1, 3600, 0]]}}` to keep epoch 1's submissions open 12 h longer, or
`{"fee": {"address": "5...", "from_epoch": 40}}`), but all validators must use the same values.

See also the [docs index](README.md).
