"""Parameters of the ``sv`` component (the v4 structural-variant task): task generation, truvari-style
matching and the composite weights. ``SVComponent.params`` holds them as plain dicts; ``SVSpec`` rebuilds these
dataclasses from a params dict for the generator and the scorer."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from ...config import Paths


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
class SVSpec:
    """What the generator and the scorer read (``task``, ``match``, ``weights``, ``paths``)."""
    task: TaskSpec
    match: MatchParams
    weights: ScoreWeights
    paths: Paths

    @classmethod
    def from_params(cls, params: dict, paths: Paths | None = None) -> "SVSpec":
        def mk(kind, d):
            return kind(**{k: _tuple(v) for k, v in d.items()})
        return cls(mk(TaskSpec, params["task"]), mk(MatchParams, params["match"]), mk(ScoreWeights, params["weights"]),
                   paths or Paths())


def _tuple(v):
    if isinstance(v, list):
        return tuple(_tuple(x) for x in v)
    return v


def default_params() -> dict:
    return {"task": dataclasses.asdict(TaskSpec()), "match": dataclasses.asdict(MatchParams()),
            "weights": dataclasses.asdict(ScoreWeights())}
