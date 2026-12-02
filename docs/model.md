# The model: fine-tuned DeepVariant weights (`.dvw`)

Every submission is a **set of weights for one fixed architecture**: the InceptionV3 network of
DeepVariant 1.10.0's WGS model (input `[100, 221, 7]`, 3 genotype classes, 378 tensors,
21,810,083 parameters). Miners change only the numbers. Validators never run miner code or miner
graphs. They rebuild the network from DeepVariant's own `keras_modeling.inceptionv3` inside the
pinned image and assign the tensors (`niome/dv/tools/dvtools.py npz2ckpt`).

## Pinned base (`niome/dv/base_spec.json`, `config.DVSpec`)

| item | value |
|---|---|
| image | `google/deepvariant:1.10.0@sha256:962e5a83b1d76aae6990625d47102785f791603f2138aa1fa9aa4fb6a2eecbe6` |
| base | `deepvariant-1.10.0-wgs` (`/opt/models/wgs`) |
| base tensor digest | `b43a1fac6b148ee63d12b5028052af24d672b6ae89691762dc3546c1ac816cea` |
| tensors | 378 `[name, shape]` pairs, Keras names (e.g. `conv2d_89/kernel`, `batch_normalization_12/moving_variance`, `classification/bias`) |
| channels | `read_base, base_quality, mapping_quality, strand, read_supports_variant, base_differs_from_ref, insert_size` |

The base exported with `niome-miner export-base` and run through `npz2ckpt` reproduces the
stock DeepVariant VCF exactly, line for line (1,764 of 1,764 lines on bench00).

## Bundle layout

A deterministic zip with stored members and fixed timestamps:

```
manifest.json   {"format": "dvw/1", "base": "deepvariant-1.10.0-wgs", "name": "...", "dtype": "float32"|"float16", "notes": "..."}
weights.npz     one plain .npy per tensor, named <tensor>.npy; all 378 present, exact names and shapes
```

Pack with `niome-miner pack model.npz --out model.dvw`, or `niome.dv.bundle.pack(weights)`.

## Identity: the model hash

`model hash = sha256 of the .dvw file` (`DVModel.file_sha256`). This is the hash committed on chain,
bound into the envelope, and the filename of a published king (`kings/<hash>.npz`).
Commit the exact file you sealed: re-packing (another name, notes or dtype) gives a different hash.

A crowned king is published as an **npz of its tensors only** (`kings/<model hash>.npz`, load with
`np.load(path, allow_pickle=False)`); the miner's `.dvw` is never published. `kings/index.json` lists
each king's `model` (committed hash) and `digest` (tensor digest); `canonical_digest` of the npz equals
`digest`. The npz can be used directly as a fine-tuning start or packed with `niome-miner pack`.

The weights themselves are identified by the **tensor digest**: sha256 over the sorted tensors of
(name, shape, little-endian float32 bytes) (`bundle.canonical_digest`, `DVModel.sha256`). Re-zipping,
renaming the manifest, or storing the same values as float16 or float32 cannot change it, so duplicate
and copy checks use it.

A commitment whose model hash is anything else (e.g. a tensor digest, as committed by older miner
tooling) is discarded with status `hash`. Kings published before npz publishing (`kings/<digest>.dvw`) are still loaded; if such a
king keeps the crown, its npz is published alongside.

## Validation (host-side, numpy only: `bundle.load`)

| check | rule |
|---|---|
| size | file ≤ 128 MB; expanded ≤ 192 MB; ≤ 1,024 members |
| zip | stored/deflate only, no encryption, no directories, no `..`, `/`-rooted, `\` or NUL names, declared sizes honoured |
| members | exactly `manifest.json` + `weights.npz`; inside, exactly the 378 `<tensor>.npy` |
| arrays | `.npy` read with `allow_pickle=False`; dtype `<f4` or `<f2`; exact shape |
| values | finite; \|w\| ≤ 100 (base max 0.546); every `moving_variance` > 1e-8 |
| fine-tune | per-tensor relative delta ‖w − base‖/‖base‖ ≤ 1.0 (the reference fine-tune reaches 0.243). This blocks permuted or rescaled copies and from-scratch networks posing as fine-tunes |

Anything else (malformed zip, JSON recursion, shape bombs, object arrays) fails closed as
`BundleError`, and the entry's status is `invalid`.

## Copy control (`validator/intake.copy_checks`, `king.dedupe`)

- **base-copy:** a global relative delta below `min_delta` (1e-4) means stock DeepVariant was
  re-uploaded.
- **duplicate:** identical weights (tensor digest), even in a differently packed `.dvw`. The defending king, then base, then the earliest
  first-seen commitment keeps priority.
- **near-copy:** the cosine of (w − base) against the defending king's or a recent king's
  (w − base) is ≥ `copy_cosine` (0.99). It is computed on a fixed seeded 1 M-coordinate sketch,
  normalised per tensor. Adding noise to a published king gives a cosine of about 1.0; independent
  fine-tunes land far below.
- **copy-output:** a VCF identical to an earlier or defending model's on the scored regions.

See also the [docs index](README.md).
