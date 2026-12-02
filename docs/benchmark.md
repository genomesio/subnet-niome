# Benchmark

This page covers what a hidden evaluation task is, how it is generated, how calls are scored, and
how a model bundle is measured offline. The validator uses this exact pipeline. The only
difference is that the validator's seed comes from a block hash and cannot be known in advance.

- Task generator: `niome/genome/` (`windows.py`, `planter.py`, `simulate.py`, `align.py`, `task.py`)
- Scorer: `niome/scoring/` (`vcfio.py`, `matcher.py`, `metrics.py`, `cli.py`), `niome/strata.py`
- DeepVariant pipeline: `niome/dv/runtime.py`; offline runner: `scripts/benchmark.py`
- Unpacked DeepVariant 1.10.0 image (no Docker): `scripts/deepvariant/pull_image.py`

## 1. Task anatomy

`python3 -m niome.genome.task --seed S --out DIR [--windows N] [--config cfg.json]`
writes:

```
DIR/
  task.json                    public metadata + n_truth, n_windows, config fingerprint
  public/                      what DeepVariant (and a miner) sees
    reads.bam, reads.bam.bai   30x 2x150 paired-end, coordinate-sorted, full GRCh38 header
    regions.bed                the evaluation windows (whole windows, including pads)
    task.json                  protocol, task_id = sha256("task:" + seed)[:16], read length, coverage
  private/                     validator only
    truth.vcf.gz(.tbi)         every planted SV, exact by construction
    confident.bed              scored regions = windows minus window_pad/2 on each side
    strata.json                per-truth labels (type, size, GT, origin, rare, difficult)
    windows.json, seed.txt
```

Identical seed and config produce byte-identical truth and reads on every machine. All randomness
comes from `seeding.rng(seed, *labels)`, which is SHA-256 → numpy `default_rng`.

### 1.1 Windows (`genome/windows.py`)

`n_windows` windows (24 per epoch) of `window_len` = 180 kb are drawn on chr1–22 and chrX.
Each window has an anchor type, drawn from `anchor_mix`:

| anchor | share | placement |
|---|---|---|
| `clinvar` | 0.4 | a random ClinVar pathogenic/likely-pathogenic SV start (`resources/clinvar_sv.tsv.gz`) |
| `mendelian` | 0.4 | a random base inside a Mendelian disease gene body (`resources/mendelian_genes.bed.gz`, HPO, 4,817 genes) |
| `random` | 0.2 | length-weighted uniform over the chromosomes |

The window is placed so that the anchor lies at a random offset in
`[window_pad, window_len - window_pad]`. A window is rejected and redrawn if it lies within 10 kb of
an existing window or if more than `max_n_frac` (1%) of its bases are N.

### 1.2 SV planting (`genome/planter.py`)

Each window gets 5–8 SVs (`svs_per_window`), all at least `min_sv_gap` (1.5 kb) apart and inside
`[window_pad, window_len - window_pad)`. No SV may be within 200 bp of an N.

1. **ClinVar-derived:** every ClinVar record that starts in the plantable region is planted with
   probability about `2 × clinvar_frac` (0.7), at its own type and length and with ±50 bp
   breakpoint jitter. Insertions, and records shorter than 50 bp, get a drawn size instead. The
   records that are not planted act as decoys, so a model cannot score by memorising ClinVar loci.
2. **Novel:** the remaining slots draw a type from `sv_types`:

| type | weight | haplotype edit | truth VCF |
|---|---|---|---|
| DEL | 0.40 | remove `ref[p:p+L]` | REF = anchor + deleted bases, ALT = anchor, SVLEN = −L |
| INS | 0.30 | insert random sequence (GC 0.41); 30% of insertions are *dispersed* copies of window sequence, half of them reverse-complemented | ALT = anchor + inserted sequence |
| DUP | 0.15 | tandem copy of `ref[p:p+L]` | written as an insertion with SVTYPE=DUP; scored as INS |
| INV | 0.10 | reverse-complement `ref[p:p+L]`, L ≥ `inv_size_min` 300 | symbolic `<INV>`, END = p+L |
| TRX | 0.05 | tandem-repeat expansion: the motif to the left of p (k ∈ {2,3,4,5,6,12,24,36,48}) repeated, L ≤ 3 kb | INS with `ORIGIN=trx` |

Sizes are log-uniform in [`size_min` 50, `size_max` 20,000] and skewed towards small events by
`size_log_skew` = 1.6 (`u ** 1.6`). After 1,000 failed placement tries the size is capped at 2 kb.

Genotypes: a share `het_frac` = 0.6 are heterozygous (0/1, on a random haplotype); the rest are 1/1.

Background variation is applied to both haplotypes. SNVs occur at rate `snv_rate` 1e-3 (60% shared
between haplotypes, 40% private) and 1–10 bp indels at `indel_rate` 1e-4. Background variants are
kept away from SV footprints so that the truth anchors stay exact.

### 1.3 Reads (`genome/simulate.py`)

For each haplotype, fragments are sampled uniformly at depth `coverage/2` (15x per haplotype, 30x total).
Fragment lengths follow N(`insert_mean` 400, `insert_sd` 50), clipped to [read_len+1, H−1]. Reads
are 2 × `read_len` 150. R1 is the forward or reverse end at random. Substitution error rises
linearly from `err_start` 0.001 to `err_end` 0.01 along the read, times a per-read lognormal(0,
0.35) factor, and erroneous bases get low Phred qualities. Read names are random 64-bit hex
strings, and the pairs from all windows are shuffled together, so names and order reveal nothing.

### 1.4 Alignment (`genome/align.py`)

minimap2 **2.28-r1209** (pinned; `tasks.source.verify_minimap2` refuses any other build) runs as
`-ax sr --secondary=no` with read group `SM:SAMPLE PL:ILLUMINA`, against the padded evaluation
windows only. Records are lifted back to GRCh38 coordinates, including mate positions and `SA` tags.
This is the protocol mode: every validator aligns identically. Reads cannot mismap to paralogs
outside the windows, so difficult-region scores are **optimistic**. The v2 full-genome index
mode was removed because validators with and without the index produced different BAMs.

The BAM always carries the full GRCh38 header and is sorted and indexed with pysam. Every input that
changes a task or its labels is pinned by sha256 (`config.RESOURCE_SHA256`: reference, `.fai`,
`.gzi`, GIAB difficult BED, Mendelian gene BED, ClinVar SV table), and validators verify them at
start-up.

### 1.5 Memory

Building a 6-window task peaks at about 300 MB RSS. DeepVariant `make_examples` stays under 500 MB,
and `call_variants` at batch 32 stays under 1 GB. The default batch of 1,024 is OOM-killed in a
1 GB cgroup. Run one heavy step at a time on small hosts.

## 2. Scoring

### 2.1 VCF parsing (`scoring/vcfio.py`)

Calls VCFs are parsed leniently but bounded: at most 500,000 records. An unreadable or invalid
file scores 0 with status `run`. SV type comes from `SVTYPE`, the symbolic ALT, or the REF/ALT
length difference. Size is |SVLEN|, or END − POS, or the REF/ALT difference. The genotype is
compared through `gt_count`, the number of ALT alleles. DUP is matched as INS.

### 2.2 Matching (`scoring/matcher.py`)

This is a dependency-free re-implementation of `truvari bench --pctseq 0 --pick single --dup-to-ins`
(truvari 5.x semantics). It is checked against real truvari on Delly 1.3.3 vs HG002 Q100 chr20:
TP 67, FP 28, FN 736, GT concordance 0.9254 (`tests/test_scoring.py::test_matches_truvari_delly_chr20`).

| step | rule (`MatchParams` defaults) |
|---|---|
| truth filter | size ≥ `sizemin` 50, ≤ 100 kb, type ∈ {DEL, INS, DUP, INV} |
| call filter | size ≥ `sizefilt` 30, ≤ 100 kb, FILTER `PASS`/`.` when `pass_only` |
| include | the entry lies within one `confident.bed` interval (truvari `coords_within`; INS end exclusive) |
| candidate pair | same type unless `typeignore`; ranges overlap after widening the truth by `refdist` 500; size similarity min/max ≥ `pctsize` 0.7; reciprocal overlap ≥ `pctovl` 0 |
| pair score | (sizesim + reciprocal overlap) / 3 × 100, with INS spans inflated by ±size/2 for the overlap |
| assignment | greedy one-to-one by (score desc, \|Δstart\|, \|Δend\|) inside truvari-style chunks (1 kb gap) |
| FP rule | an unmatched call < `sizemin` is neither a TP nor an FP |
| genotype | correct iff `gt_count` is equal (0/1 vs 1/1) |

### 2.3 Strata (`strata.py`, `scoring/metrics.py`)

Each variant gets a set of stratum keys. Truth SVs are labelled for recall (TP_base, FN) and calls
for precision (TP_comp, FP), which is the truvari convention:

| stratum | membership |
|---|---|
| `all` | every scored variant |
| `rare` | within 500 bp (`RARE_PAD`) of a Mendelian gene body or a ClinVar P/LP SV breakpoint |
| `difficult` | within 100 bp (`DIFFICULT_PAD`) of the GIAB v3.5 all-difficult union |
| `TYPE:BIN` | TYPE ∈ {DEL, INS, INV} × BIN ∈ {50-300, 300-1000, 1000-5000, 5000-inf} (12 bins) |

Counts are stored as `counts[window, stratum, 6]` with columns
`TP_base, FN, TP_comp, FP, TP_base_GT_ok, TP_comp_GT_ok`. The window is the unit of independence for
the bootstrap.

### 2.4 Composite (`ScoreWeights`)

```
strict(s)  : a TP whose genotype is wrong counts as both an FN and an FP
E(s)       = max(0, 1 − (FN + FP) / truth)   over strict counts; 0 when s has no truth
macro      = mean E over the TYPE:BIN strata that contain at least one truth SV or one call
composite  = 0.55·macro + 0.30·E(rare) + 0.15·E(difficult)
```

Protocol v4 scores **errors, genotype-strict** (v3 and earlier: 0.40 macro-F1 + 0.30 F1(rare) +
0.15 F1(difficult) + 0.15 genotype-F1). Every miss, false call or wrong genotype costs 1/truth of a
component, so a model that accepts many decoys scores 0 however many real SVs it finds. On the v4
benchmark tasks a model fine-tuned briefly or on other data plateaus far below one that saw the task
(§4.0): the score is easy to reach by memorising a task and hard to raise on unseen ones.

Component keys in reports: `macro`, `rare`, `difficult`, `all` (E on all SVs), plus `f1` and
`gt_concordance` (informational, not weighted). The composite lies in [0, 1] and is published as a
percentage. Because of the macro average, a 1 kb insertion counts as much as a 100 bp deletion.

Component keys in reports: `macro_f1`, `rare_f1`, `difficult_f1`, `genotype`, `f1`.
The composite lies in [0, 1] and is published as a percentage. `f1` (F1 on `all`) is reported but
not weighted. Because of the macro average, a 1 kb insertion counts as much as a 100 bp deletion.
Large insertions and inversions are rare in each task, but each one moves the score a lot.

### 2.5 Paired bootstrap (`metrics.paired_bootstrap`)

Two models scored on the same task are compared by resampling **windows** with replacement,
jointly for both models (`reps` = `bootstrap_reps` 1,000, seeded from the task seed so every validator
agrees). The composite of each resample is computed from the summed counts. The function returns the
observed difference, the [α/2, 1−α/2] quantiles (α = 0.05) and P(diff ≤ 0). A challenger needs
`diff ≥ margin` **and** `ci_lo > 0`. See [validation.md](validation.md) for the full rule.

## 3. Running the benchmark

```bash
python3 scripts/benchmark.py [MODEL.dvw ...] [--tasks 4] [--windows 6] [--seed-prefix bench] \
    [--workdir work/bench] [--dv-root /opt/dv-root] [--base-npz work/dv_ref/base.npz] [--out report_dv.json]
```

1. Builds task `bench-<i>` in `<workdir>/bench<ii>` in a subprocess, or reuses it. The `bench-*`
   seeds are disjoint from the `train-*` seeds used by `scripts/finetune_dv.py`, so the results
   are held out.
2. Runs the validator's exact DeepVariant pipeline (`dv/runtime.py`). `make_examples` runs once
   per task with stock calling flags, and examples are filtered to SV-sized sites (≥ 30 bp). Then
   `call_variants` and `postprocess_variants` run once per model. Stock DeepVariant (`base`) is
   always included.
3. Scores every VCF with `metrics.evaluate`. It reports per-task composites, a pooled summary per
   model (components, plus TP/FN/FP/P/R/F1/GT per stratum), and a 2,000-rep paired bootstrap of
   every model against base. `would_dethrone` applies the epoch rule (diff ≥ `margin` and CI low > 0).

To score a single calls VCF by hand: `python3 -m niome.scoring.cli --task DIR --calls calls.vcf.gz [--json out.json]`.