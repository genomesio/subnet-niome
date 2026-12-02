# Mining (v3)

You submit **fine-tuned weights for DeepVariant 1.10.0 WGS** as a `.dvw` bundle. You don't
submit code.

1. **Start from the base:** `niome-miner export-base base.npz --dv-root /opt/dv-root`
   (get the rootfs with `scripts/deepvariant/pull_image.py`).
2. **Train.** The reference recipe is `scripts/finetune_dv.py` ([training.md](training.md)). Any
   training method is allowed, as long as the result keeps all 378 tensor names and shapes.
3. **Pack:** `niome-miner pack model.npz --out model.dvw --base base.npz`
4. **Validate** with the validator's exact checks:
   `niome-miner validate model.dvw --base base.npz`. This prints the model hash (sha256 of the `.dvw`),
   the tensor digest, and the delta from base. Seal and commit this exact file: re-packing changes the hash.
5. **Evaluate locally** against stock DeepVariant on a task you built:
   `python3 -m niome.genome.task --seed s --out work/t --windows 6`, then
   `niome-miner eval model.dvw --task work/t --base base.npz --dv-root /opt/dv-root`.
   Use `scripts/benchmark.py` for a multi-task paired bootstrap.
6. **Seal** to every validator key published in the key sources, for the epoch whose window is open:
   `niome-miner seal model.dvw --netuid N --wallet.name M --wallet.hotkey H --out model.env --key-source https://niome-leaderboard.genomes.io/api/validator-key`

   - `--key-source` is the URL of a validator's `validator_key.json` (served from its `--public` directory), or of a backend that serves a combined JSON list of `{"hotkey", "key"}` entries. Repeat the option for each source.
   - Only keys from hotkeys that currently hold a validator permit are used.
   - Use HTTPS URLs that you trust. The key source is the trust anchor, so a wrong URL means your model is sealed to the wrong key.
7. **Pay the submission fee** (0.2 TAO per hotkey per epoch, from the hotkey's coldkey):
   `niome-miner pay --netuid N --wallet.name M --wallet.hotkey H` prints a payment reference
   `<block>-<extrinsic index>`. One payment covers every re-commit until the window closes; at close
   it is used up, so pay again for the next epoch. One payment backs one hotkey only.
8. **Host** `model.env` at any public http(s) URL, then **commit**:
   `niome-miner submit --envelope model.env --url https://... --payment <block>-<index> --netuid N --wallet.name M --wallet.hotkey H`
   (or `--pay` instead of `--payment` to pay and commit in one step).
9. `niome-miner status` shows the open window, its close block, the fee, and your commitment.
   Epochs can be extended: pass `--schedule-source https://<validator>/schedule.json` (or set
   `NIOME_SCHEDULE_SOURCE`) to `seal`, `pay`, `submit` and `status` so they use the current windows.
   Re-seal and re-commit every epoch, and whenever validator keys change.

## What wins

- You need to beat the reigning king (stock DeepVariant at genesis) by 0.05 composite, with a
  paired bootstrap lower bound above 0, on that epoch's hidden task.
- Weights are winner-take-all by default (`king_share` 1.0, `max_runners_up` 0). If runner-up
  payouts are enabled, runners-up are paid only if they score above stock DeepVariant on the same task.

## What is rejected

| status | cause |
|---|---|
| `base-copy` | stock weights, or an almost unchanged copy |
| `duplicate` | same tensors as another entry |
| `near-copy` | a re-perturbation of a king |
| `copy-output` | identical calls to another entry |
| `invalid` | bad bundle, or a tensor moved more than 1.0× its base norm |
| `fetch`, `hash`, `decrypt`, `no-key` | the envelope or commitment is wrong |
| `unpaid` | no valid fee payment for this epoch's window (missing, too small, wrong sender/recipient, paid in another window) |
| `fee-reused` | the payment already backs another hotkey |

## Privacy

Everyone sees that your hotkey submitted, and the model hash. Only the validators you sealed to see
the weights, and only for the epoch. Your weights become public only if you are crowned king, as `kings/<model hash>.npz`
(tensors only; your `.dvw` itself is never published).

See also the [docs index](README.md).
