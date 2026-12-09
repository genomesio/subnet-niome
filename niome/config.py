"""Protocol constants and tunable parameters.

Only the owner's validator builds tasks and scores models (other validators copy its weights), but every
input that changes a task or a score still lives here or in the task component's params, so a round can be
re-derived for audit from the published seed. The task itself is a component (``niome/components/``) named by
``ComponentSpec``; its params, generator version and pinned inputs make up ``Config.task_fingerprint``.
Changing the component, its params or version, a pinned resource, the minimap2 version or the DeepVariant image
is a protocol change and must bump ``PROTOCOL_VERSION``.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field

PROTOCOL_VERSION = 6
COMMIT_PREFIX = "svs6"
KEY_PREFIX = "svsk1"
MAX_COMMIT_BYTES = 512

# channel commitments (per hotkey): miners submit on 0
CHANNEL_PERIODIC = 0

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCES = os.environ.get("NIOME_RESOURCES", os.path.join(REPO_ROOT, "resources"))
CACHE = os.path.join(RESOURCES, "cache")


def _tool(env: str, *rel: str, fallback: str) -> str:
    if os.environ.get(env):
        return os.environ[env]
    p = os.path.join(REPO_ROOT, "tools", *rel)
    return p if os.path.exists(p) else fallback


MINIMAP2 = _tool("NIOME_MINIMAP2", "minimap2-2.28_x64-linux", "minimap2", fallback="minimap2")
MINIMAP2_VERSION = "2.28-r1209"

# sha256 of the shared pinned inputs (the reference is used by every component; the rest by ``sv``); the owner
# refuses to build tasks from anything else. Component-specific pins live in the component (e.g. rd/data/)
RESOURCE_SHA256 = {
    "reference": "3c8def6d325c5d1e934b2dd530c4d1709f027677a15859467071fddf3fff2026",
    "reference.fai": "502a1b8fb73ccd53285c28a0f12df90c818b4fe3de1e862ef47c593ef1a0a4b4",
    "reference.gzi": "fe3ebfedf084663bc04c2f23c7e0bcd29c15cb065482542bacaeeb660ef98d31",
    "difficult_bed": "e6119692ce74779459466c2617563b1da5677cbec7ec4dd5219f08d43a262930",
    "mendelian_bed": "ce79c1972aeddfaa0ee8255568682fdda0ea69a9a2bd3a94dd457adbf139e4ab",
    "clinvar_sv": "44a3ddc96858f775ca06e331bd740aeefd1b5d85ca14d6da0cdaffc0ec8d963f",
}


@dataclass(frozen=True)
class Paths:
    reference: str = os.path.join(CACHE, "GRCh38.fa.gz")
    difficult_bed: str = os.path.join(CACHE, "difficult.bed.gz")
    mendelian_bed: str = os.path.join(RESOURCES, "mendelian_genes.bed.gz")
    clinvar_sv: str = os.path.join(RESOURCES, "clinvar_sv.tsv.gz")
    rd_dir: str = os.path.join(RESOURCES, "rd")    # rd component: bundle/, giab/, GRCh38.sr.mmi (rd/prepare.py)


@dataclass(frozen=True)
class EpochSpec:
    genesis_block: int = 20_000                # block at which epoch 0 starts
    epoch_blocks: int = 14400              # 2 days at 12 s/block (21_600 = 3 days)
    block_time_s: float = 12.0
    weights_interval_blocks: int = 360    # re-assert weights at this cadence
    submission_close_offset: int = 14400 - 3600   # commitments after this offset roll to next epoch
    recommit_until_block: int = 9637000  # legacy latest-write behavior through this block, inclusive
    # Per-epoch extensions: ((epoch, extra_submission_blocks, extra_eval_blocks), ...). extra_submission
    # moves that epoch's close (and seed) later; both push its end, so every later epoch starts later by
    # their sum. Earlier epochs never move. An extension may target the current epoch, but must not move a
    # boundary that has already passed (extra_submission needs close(e) still ahead, extra_eval needs the
    # end of e still ahead). The validator locks accepted extensions into state.json (Schedule.adopt).
    # e.g. ((1, 3600, 0),) -> epoch 1 accepts submissions 3600 blocks (12 h) longer.
    extensions: tuple = ()
    seed_delay_blocks: int = 10           # task seed = hash(block at close + delay)
    margin: float = 0.025                  # challenger must beat king by this composite margin
    bootstrap_reps: int = 1_000
    bootstrap_alpha: float = 0.05         # and the lower CI of the paired diff must exceed 0
    king_share: float = 1.0              # 1.0 = winner-take-all
    runner_up_decay: float = 0.5
    max_runners_up: int = 0
    owner_uid: int = 119                    # burn target; also owns the genesis king (base DeepVariant)
    threads: int = 8
    copy_cosine: float = 0.99             # delta-from-base cosine vs king / recent kings => near-copy
    min_delta: float = 1e-4               # global relative delta below this = copy of the base
    max_attempts: int = 3                 # an epoch that keeps failing is skipped after this many tries
    recent_kings: int = 8                 # kings kept for near-copy checks
    keep_epochs: int = 30                 # epoch summaries kept in state


@dataclass(frozen=True)
class FeeSpec:
    """Submission fee: a hotkey's commitment for epoch e is evaluated only if it references a TAO
    transfer of at least ``amount_rao`` to ``address`` from the hotkey's owner coldkey (or the hotkey
    itself), made before the commitment. Legacy re-commits through ``EpochSpec.recommit_until_block``
    may reuse the same payment; only the selected entry is evaluated. A payment is used up only when
    it backs an entry at an epoch's close (evaluation start), otherwise it carries over to later epochs
    (validator/fees.py)."""
    address: str = "5HEpXhHdZ1wDLee2KJVNQDXqL9X9k8MDT6rQUm2pX2NCv4sn"                     # fee wallet (ss58); empty = no fee
    amount_rao: int = 200_000_000         # 0.2 TAO
    from_epoch: int = 1                   # first epoch the fee is enforced in

    def required(self, epoch: int) -> bool:
        return bool(self.address) and epoch >= self.from_epoch


@dataclass(frozen=True)
class DVSpec:
    """The pinned DeepVariant base every submission fine-tunes."""
    backend: str = "chroot"               # chroot (unpacked image rootfs) | docker
    root: str = os.environ.get("NIOME_DV_ROOT", "/opt/dv-root")
    image: str = ("google/deepvariant:1.10.0@sha256:"
                  "962e5a83b1d76aae6990625d47102785f791603f2138aa1fa9aa4fb6a2eecbe6")
    batch_size: int = 32
    threads: int = 1
    timeout_s: int = 3_600


@dataclass(frozen=True)
class ComponentSpec:
    """Which task component builds and scores the epoch's task, and its params (overrides of the component's
    defaults, see ``niome/components/<name>/``). How DeepVariant runs (anchored or standard calling) is decided
    by the task itself (task.json ``call_mode``)."""
    name: str = "rd"
    params: dict = field(default_factory=dict)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    component: ComponentSpec = field(default_factory=ComponentSpec)
    epoch: EpochSpec = field(default_factory=EpochSpec)
    fee: FeeSpec = field(default_factory=FeeSpec)
    dv: DVSpec = field(default_factory=DVSpec)

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        """Load optional JSON overrides: {"component": {"name": "sv", "params": {"task": {"n_windows": 4}}},
        "epoch": {...}}. Keyword overrides merge into the file's values (component params merged per key)."""
        data = {}
        if path:
            with open(path) as fh:
                data = json.load(fh)
        
        for k, v in overrides.items():
            if k == "component":
                c = data.setdefault("component", {})
                if "name" in v:
                    c["name"] = v["name"]
                p = c.setdefault("params", {})
                for pk, pv in v.get("params", {}).items():
                    p[pk] = {**p[pk], **pv} if isinstance(p.get(pk), dict) and isinstance(pv, dict) else pv
            else:
                data.setdefault(k, {}).update(v)
        print(f"Extra Config data: {data}", flush=True)
        kw = {}
        for f in dataclasses.fields(cls):
            base = f.default_factory()
            sub = data.get(f.name, {})
            if sub and f.name == "component":
                base = ComponentSpec(sub.get("name", base.name), dict(sub.get("params", {})))
            elif sub:
                fixed = {k: tuple(map(tuple, v)) if isinstance(v, list) and v and isinstance(v[0], list)
                         else tuple(v) if isinstance(v, list) else v for k, v in sub.items()}
                base = dataclasses.replace(base, **fixed)
            kw[f.name] = base
        return cls(**kw)

    def task_component(self):
        """(component, resolved params) named by ``self.component``."""
        from .components import from_config
        return from_config(self)

    def task_fingerprint(self) -> dict:
        comp, params = self.task_component()
        return {"protocol": PROTOCOL_VERSION, **comp.fingerprint(params)}
