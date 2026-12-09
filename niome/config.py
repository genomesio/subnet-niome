"""Protocol constants and tunable parameters.

Everything a validator needs to agree with other validators on lives here, so
that two honest validators given the same seed produce byte-identical tasks and
identical scores. Changing any value in ``TaskSpec`` or ``MatchParams`` is a
protocol change and must bump ``PROTOCOL_VERSION``.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field

PROTOCOL_VERSION = 4
COMMIT_PREFIX = "svs4"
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

# sha256 of every input that changes tasks or labels; validators refuse to run on anything else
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


@dataclass(frozen=True)
class TaskSpec:
    """How a hidden evaluation genome is generated."""
    n_windows: int = 24
    window_len: int = 180_000
    window_pad: int = 2_000            # flanks without SVs, so reads span every breakpoint
    max_n_frac: float = 0.01
    chroms: tuple = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX",)
    # window anchor mix: ClinVar SV loci / Mendelian gene bodies / uniform random
    anchor_mix: tuple = (("clinvar", 0.4), ("mendelian", 0.4), ("random", 0.2))
    svs_per_window: tuple = (6, 10)    # v4 (was 5-8)
    min_sv_gap: int = 800              # minimum spacing between planted SV footprints (v4; was 1500)
    sv_types: tuple = (("DEL", 0.35), ("INS", 0.30), ("DUP", 0.15), ("INV", 0.10), ("TRX", 0.10))  # v4: TRX 0.05->0.10
    # TRX = tandem-repeat expansion (an INS that copies the local motif); scored as INS
    size_min: int = 50
    size_max: int = 20_000
    size_log_skew: float = 1.3         # >1 skews the log-uniform draw towards small events (v4; was 1.6)
    inv_size_min: int = 300
    clinvar_frac: float = 0.35         # fraction of SVs whose size/type is drawn from a nearby ClinVar record
    het_frac: float = 0.75             # heterozygous SVs carry half the read evidence
    # read simulation
    coverage: float = 10.0             # v4: 10x (earlier 30x) so genotypes and weak SVs are not trivial
    read_len: int = 150
    insert_mean: int = 400
    insert_sd: int = 80                # v4 (was 50)
    err_start: float = 0.001
    err_end: float = 0.015             # v4 (was 0.01)
    indel_err_frac: float = 0.05
    snv_rate: float = 1e-3
    indel_rate: float = 1e-4
    # alignment
    align_threads: int = 8
    split_merge_min_del: int = 50      # merge split reads spanning deletions >= this (0 = off)
    # v4 candidates (genome/decoys.py): every planted SV as an exact allele, plus hard decoys the
    # model must reject from read evidence alone. Decoys never match a truth SV (size or distance).
    decoy_phantom_ratio: float = 3.0   # phantom SVs per real SV: planter draws never applied to the reads
    decoy_near_ratio: float = 3.0      # near-miss decoys per real SV (same type, wrong size); 3.0 = three each
    decoy_gap: int = 1_000             # phantoms keep this far from every real SV footprint (> refdist)
    decoy_shift: tuple = (1, 40)       # near-miss breakpoint offset range (bp), either side
    decoy_size_lo: tuple = (0.55, 0.68)  # near-miss size factor ranges (must stay < pctsize or > 1/pctsize)
    decoy_size_hi: tuple = (1.47, 1.8)


@dataclass(frozen=True)
class MatchParams:
    """truvari-bench-compatible matching (pctseq=0: breakpoint + size only)."""
    refdist: int = 500
    pctsize: float = 0.9               # v4: a call must get the size within 10% (was 0.7)
    pctovl: float = 0.0
    sizemin: int = 50
    sizefilt: int = 30
    dup_to_ins: bool = True
    pass_only: bool = True
    typeignore: bool = False


@dataclass(frozen=True)
class ScoreWeights:
    """v4: every component is a genotype-strict error rate, 1 - (FN + FP) / truth clamped at 0 (a match
    with the wrong genotype is both a FN and a FP), so each mistake costs 1/truth of the component."""
    macro: float = 0.55          # mean over (type x size-bin) strata
    rare: float = 0.30           # SVs overlapping Mendelian genes / ClinVar-derived
    difficult: float = 0.15      # SVs inside GIAB difficult regions

    def as_dict(self):
        return dataclasses.asdict(self)


SIZE_BINS = ((50, 300), (300, 1_000), (1_000, 5_000), (5_000, 10**9))
SCORED_TYPES = ("DEL", "INS", "INV")


@dataclass(frozen=True)
class EpochSpec:
    genesis_block: int = 9608000                # block at which epoch 0 starts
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
    min_len: int = 30                     # SV-sized candidate filter (== MatchParams.sizefilt)
    candidates: str = "anchored"          # anchored (v4): the task's private/candidates.vcf.gz (truth + decoys)
    postprocess: str = "argmax"           # argmax (v4): model genotype as-is (dvtools cvo2vcf) | dv: postprocess_variants
    threads: int = 1
    timeout_s: int = 3_600


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    task: TaskSpec = field(default_factory=TaskSpec)
    match: MatchParams = field(default_factory=MatchParams)
    weights: ScoreWeights = field(default_factory=ScoreWeights)
    epoch: EpochSpec = field(default_factory=EpochSpec)
    fee: FeeSpec = field(default_factory=FeeSpec)
    dv: DVSpec = field(default_factory=DVSpec)

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Config":
        """Load optional JSON overrides: {"task": {"n_windows": 4}, "epoch": {...}}."""
        data = {}
        if path:
            with open(path) as fh:
                data = json.load(fh)
        
        for k, v in overrides.items():
            data.setdefault(k, {}).update(v)
        print(f"Extra Config data: {data}", flush=True)
        kw = {}
        for f in dataclasses.fields(cls):
            base = f.default_factory()
            sub = data.get(f.name, {})
            if sub:
                fixed = {k: tuple(map(tuple, v)) if isinstance(v, list) and v and isinstance(v[0], list)
                         else tuple(v) if isinstance(v, list) else v for k, v in sub.items()}
                base = dataclasses.replace(base, **fixed)
            kw[f.name] = base
        return cls(**kw)

    def task_fingerprint(self) -> dict:
        return {"protocol": PROTOCOL_VERSION, "task": dataclasses.asdict(self.task),
                "minimap2": MINIMAP2_VERSION, "resources": RESOURCE_SHA256,
                "match": dataclasses.asdict(self.match), "weights": self.weights.as_dict()}
