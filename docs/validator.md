# Validating

## Requirements

- CPU only (no GPU needed). numpy, pysam, cryptography, and minimap2 **2.28-r1209**.
- DeepVariant 1.10.0, as either:
  - **chroot** (default): an unpacked image rootfs (`python3 scripts/deepvariant/pull_image.py
    /opt/dv-root 1.10.0`, ~2.1 GB). Needs root for `chroot`.
  - **docker**: `--dv-backend docker`, which runs the pinned digest with `--network none`. This
    backend is untested in this repo.
- GRCh38 and resources (`scripts/build_resources.py`; for the `rd` component also
  `python3 -m niome.components.rd.prepare`, which adds about 9 GB). They are verified against their pins
  (`config.RESOURCE_SHA256`, `rd/component.py::PINS`) before every build. `rd` also reads the 1000 Genomes
  S3 mirror while building a task.
- About 1 GB RAM per heavy step (`call_variants` batch 32), and about 3 GB of disk per epoch.
- A public static directory (any web server) for submissions lists, leaderboards and king bundles.

Only the owner's validator needs any of this. Every other validator runs as a **follower**, which copies
the owner's weights and needs only a wallet and an RPC endpoint:

```bash
niome-validator --netuid N --wallet.name V --wallet.hotkey H --workdir /data/svs-follow
```

## Run

```bash
niome-validator --role owner --netuid N --wallet.name V --wallet.hotkey H \
    --workdir /data/svs --public /srv/svs-public --dv-root /opt/dv-root --config <config.json>
```

On first start the owner's validator:

- creates `<workdir>/envelope.key` (mode 0600; it refuses to read a looser file) and writes
  its public key to `<public>/validator_key.json` (`{"hotkey", "key"}`). Serve `--public` over
  HTTPS and give miners that URL: they pass it to `niome-miner seal --key-source`. Nothing is
  committed on chain for the key;
- exports the base weights to `<workdir>/base.npz` and checks them against the pinned digest.

Each poll it:

- evaluates the newest epoch whose seed block exists, with at most 3 attempts per epoch;
- publishes `submissions/epoch_<e>.json`, `periodic/epoch_<e>.json` and, for a new king,
  `kings/<hash>.npz` (weights only);
- sets weights by hotkey, re-asserting them every 360 blocks. A failed epoch keeps the previous
  weights.

## Dev mode

`--mock chain.json` uses a MockChain and accepts `file://` envelope URLs.
`scripts/run_local_epoch.py --fresh` runs a two-epoch scenario with real DeepVariant and adversarial
miners, and prints `LOCAL_EPOCH_OK`.

See also the [docs index](README.md).
