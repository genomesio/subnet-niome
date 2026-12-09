# Benchmark

This page covers what a hidden evaluation task is, how it is generated, how calls are scored, and
how a model bundle is measured offline. The validator uses this exact pipeline. The only
difference is that the validator's seed comes from a block hash and cannot be known in advance.

Tasks are built and scored by **task components** (`niome/components/`, contract in
`niome/components/SKILL.md`, checked by `python3 -m niome.components.conformance`). The configured one
(`ComponentSpec`) decides the epoch's task. Sections 1–2 describe `sv`, section 4 describes `rd`.

- `sv` task generator: `niome/components/sv/genome/` (`windows.py`, `planter.py`, `simulate.py`, `align.py`, `task.py`)
- `sv` scorer: `niome/components/sv/scoring/` (`vcfio.py`, `matcher.py`, `metrics.py`), `niome/components/sv/strata.py`
- `rd`: `niome/components/rd/` (`stress.py`, `design.py`, `render.py`, `qc.py`, `evaluate.py`, `prepare.py`)
- Any component: `niome-task` and `niome-score` (`niome/components/cli.py`)
- DeepVariant pipeline: `niome/dv/runtime.py`; offline runner: `scripts/benchmark.py`
- Unpacked DeepVariant 1.10.0 image (no Docker): `scripts/deepvariant/pull_image.py`

## 1. Task anatomy (`sv`)

`niome-task --component sv --seed S --out DIR [--windows N] [--config cfg.json]`
writes:

```
DIR/
  task.json                    component, version, protocol, params (+ sha256), call_mode anchored,
                               samples [{id SAMPLE, bam, regions, candidates}], n_truth, n_windows, fingerprint
  files.json                   every file of the task (deterministic tar, task digest)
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

### 1.1 Windows (`sv/genome/windows.py`)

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

### 1.2 SV planting (`sv/genome/planter.py`)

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

### 1.3 Reads (`sv/genome/simulate.py`)

For each haplotype, fragments are sampled uniformly at depth `coverage/2` (15x per haplotype, 30x total).
Fragment lengths follow N(`insert_mean` 400, `insert_sd` 50), clipped to [read_len+1, H−1]. Reads
are 2 × `read_len` 150. R1 is the forward or reverse end at random. Substitution error rises
linearly from `err_start` 0.001 to `err_end` 0.01 along the read, times a per-read lognormal(0,
0.35) factor, and erroneous bases get low Phred qualities. Read names are random 64-bit hex
strings, and the pairs from all windows are shuffled together, so names and order reveal nothing.

### 1.4 Alignment (`sv/genome/align.py`)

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

## 2. Scoring (`sv`)

### 2.1 VCF parsing (`sv/scoring/vcfio.py`)

Calls VCFs are parsed leniently but bounded: at most 500,000 records. An unreadable or invalid
file scores 0 with status `run`. SV type comes from `SVTYPE`, the symbolic ALT, or the REF/ALT
length difference. Size is |SVLEN|, or END − POS, or the REF/ALT difference. The genotype is
compared through `gt_count`, the number of ALT alleles. DUP is matched as INS.

### 2.2 Matching (`sv/scoring/matcher.py`)

This is a dependency-free re-implementation of `truvari bench --pctseq 0 --pick single --dup-to-ins`
(truvari 5.x semantics). It is checked against real truvari on Delly 1.3.3 vs HG002 Q100 chr20:
TP 67, FP 28, FN 736, GT concordance 0.9254 (`tests/test_scoring.py::test_matches_truvari_delly_chr20`).

| step | rule (`MatchParams` defaults, params `match`) |
|---|---|
| truth filter | size ≥ `sizemin` 50, ≤ 100 kb, type ∈ {DEL, INS, DUP, INV} |
| call filter | size ≥ `sizefilt` 30, ≤ 100 kb, FILTER `PASS`/`.` when `pass_only` |
| include | the entry lies within one `confident.bed` interval (truvari `coords_within`; INS end exclusive) |
| candidate pair | same type unless `typeignore`; ranges overlap after widening the truth by `refdist` 500; size similarity min/max ≥ `pctsize` 0.7; reciprocal overlap ≥ `pctovl` 0 |
| pair score | (sizesim + reciprocal overlap) / 3 × 100, with INS spans inflated by ±size/2 for the overlap |
| assignment | greedy one-to-one by (score desc, \|Δstart\|, \|Δend\|) inside truvari-style chunks (1 kb gap) |
| FP rule | an unmatched call < `sizemin` is neither a TP nor an FP |
| genotype | correct iff `gt_count` is equal (0/1 vs 1/1) |

### 2.3 Strata (`sv/strata.py`, `sv/scoring/metrics.py`)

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

### 2.4 Composite (`ScoreWeights`, params `weights`)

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

### 2.5 Paired bootstrap (`components/base.py::paired_bootstrap`)

Two models scored on the same task are compared by resampling the task's **units** (axis 0 of the
counts: windows for `sv`, patients for `rd`) with replacement,
jointly for both models (`reps` = `bootstrap_reps` 1,000, seeded from the task seed so every validator
agrees). The composite of each resample is computed from the summed counts. The function returns the
observed difference, the [α/2, 1−α/2] quantiles (α = 0.05) and P(diff ≤ 0). A challenger needs
`diff ≥ margin` **and** `ci_lo > 0`. See [validation.md](validation.md) for the full rule.

## 3. Running the benchmark

```bash
python3 scripts/benchmark.py [MODEL.dvw ...] [--component sv|rd] [--tasks 4] [--windows 6] [--patients N] \
    [--params JSON] [--seed-prefix bench] [--workdir work/bench] [--dv-root /opt/dv-root] \
    [--base-npz work/dv_ref/base.npz] [--out report.json]
```

1. Builds task `bench-<i>` with the component in `<workdir>/<component>/bench<ii>`, or reuses it when its
   `task.json` has the same params hash and component version. The `bench-*` seeds are disjoint from the
   `train-*` seeds used by `scripts/finetune_dv.py`, so the results are held out.
2. Runs the validator's exact pipeline (`validator/evaluate.py::run_models`): `make_examples` once per
   sample in the task's call mode, then `call_variants` and the VCF step once per model. Stock
   DeepVariant (`base`) is always included.
3. Scores every model with the component's `evaluate` and `score`. It reports per-task composites, a
   pooled summary per model (components and the per-stratum counts), and a 2,000-rep paired bootstrap of
   every model against base. `would_dethrone` applies the epoch rule (diff ≥ `margin` and CI low > 0).

To score calls by hand: `niome-score --task DIR --calls SAMPLE=calls.vcf.gz [--calls P002=p2.vcf.gz ...]
[--json out.json]` (the component, version and params come from the task's `task.json`).

## 4. The `rd` task (rare-disease panel, short reads)

Ported from Vinh's research pipeline uc04sim 0.6.0 (short-read track). Each task is a cohort of
**patients**: real 1000 Genomes high-coverage reads of a base person over an inherited-anaemia /
paralog-gene panel (HBB, HBA1/2, G6PD, PKLR, SLC4A1, KLF1, GBA1, CYP21A2, VWF, CFH, …; `rd/data/panel.json`,
`rd/data/catalogue.tsv`: 58 verified named alleles in 55 units), with alleles planted into the reads.
`niome-task --component rd --seed S --out DIR [--patients N]`.

### 4.1 Build (`rd/component.py::build`)

**Templates only (protocol 6).** The package ships templates, not round coordinates: the panel and
homolog regions (`rd/data/panel.json`), the catalogue, the params and pinned GIAB BED files. Every other
coordinate of a round (control regions, stress windows, planted positions) is drawn from the seed. Training
and eval use the same generator: the validator builds with the chain seed, miners build training tasks with
any seed of their own. There is no train/eval split and no public window list.

1. **Control regions** (`pools.py`). Control SNVs check plain calling in "easy" DNA, where short reads
   map without trouble. Each round draws `controls.n_regions` (4) of them from GIAB v3.3
   `Union/GRCh38_notinalldifficultregions.bed.gz`, the genome left after removing every known hard part
   (repeats, segmental duplications, low mappability, extreme GC content, the MHC). Easy intervals must be
   autosomal and ≥ `min_bp` (2 kb) long. Each is cut at a seeded offset to at most `max_bp` (10 kb).
   A region must have no N bases and stay ≥ 1 Mb from the panel, homolog regions and the other picks.
   Intervals are tested by full overlap with those 1 Mb buffers.
2. **Stress windows** (`stress.py`). These are sites where short-read callers are weak, taken only from
   GIAB v3.3 GRCh38 stratifications (never from where a caller failed):
   - homopolymers 7–20 bp (one base repeated, e.g. `AAAAAAAA`);
   - perfect di/tri/tetra repeats ≤ 40 bp (a 2–4 base unit repeated);
   - segmental duplications (long stretches copied elsewhere in the genome);
   - 250-mer non-unique sequence (a 250 bp read cannot be placed uniquely).

   `per_context` (6) windows per context are drawn with the round seed from these lists, 20 kb apart.
   No interval may overlap any 1 Mb buffer around the panel, homolog and control regions.
   - **One label per tract.** A tract inside the list of an earlier context, in the fixed order
     homopolymer, low_mappability, segdup, str, is skipped by the later contexts. For example, a segdup
     window never lies in low-mappability sequence.
   - **Repeat tracts.** These are kept only where 1000 Genomes people carry a one-unit indel (probability
     = its allele frequency, direction followed; `sites = population`). The variants one real carrier
     has within 50 bp are planted alongside, but only when they are certainly on the same chromosome copy
     as the indel. The calls are unphased (they don't say which copy a variant is on), so this needs the
     carrier to be homozygous for the indel or for the variant.

   The windows change every round and are unknown until the seed exists.

   Every window is then placed with the round seed: the tract starts a uniform `[min_edge_bp,
   window_bp − min_edge_bp − tract]` into a `window_bp` (2 kb) window, so the planted site cannot be read
   off the regions given to the caller.

   **Stress mutations** (`stress.py::stress_variant`, `linked_rows`). What is planted at a stress window
   depends on its context. Every variant is written left-aligned (shifted as far left as it can go, the way
   callers report an indel in a repeat), so the truth matches the call exactly.

   | context | tract (validated in `_feature` against the reference) | planted mutation |
   |---|---|---|
   | `homopolymer` | the whole run of one base, 7–20 bp, no N | one base added or removed (`+1 unit` / `-1 unit`), anchored on the base just before the run |
   | `str` | a perfect 2–4 base unit repeated, ≤ 40 bp, ≥ 2 full copies | one unit added or removed, same anchor |
   | `segdup` | a 200 bp stretch inside an interval ≥ 400 bp, no N, ≥ 3 different bases | one SNV (single-letter change) at a seeded position of the stretch, to a seeded other base |
   | `low_mappability` | as `segdup` | as `segdup` |

   - **Direction of a repeat indel.** With `sites = population` the window fixes it: insertion or deletion,
     drawn in proportion to how often 1000 Genomes people carry each (`direction`, `population_af` in
     `private/stress_windows.json`). Without population sites it is a seeded coin flip.
   - **Linked variants.** A repeat indel carries the real carrier's neighbours (`linked`, within 50 bp,
     certainly in cis as above). They are planted as extra members of the same stress unit
     (`STRESS_<pid>_<k>_L<i>`) on the same chromosome copy, so the unit is correct only if every member is
     called. Neighbours that touch the edited bases, symbolic alleles and changes ≥ 50 bp are not copied, and
     copied neighbours never overlap each other.
   - **SNV spacing.** A stress SNV is never within 50 bp of another planted variant of the patient
     (100 seeded tries, else another window of the context is tried).
3. **Design** (`design.py`, the only stage that writes truth). Per patient: a type (affected, carrier,
   null, decoy; `design.type_mix` or fixed `type_counts`), a gene and its alleles (catalogue units,
   rule-generated novel frameshifts in coding exons, hom / compound het in trans / hemizygous / het by
   inheritance), a base person not carrying the planted alleles (ancestry-plausible from the allele's
   observed populations), two control SNVs in the round's control regions (never within 20 bp of the
   base's own variants), `design.stress.per_patient` (8) stress
   units (see the next paragraph), a depth in `depth_band`.

   **Stress units per patient.** A patient gets stress units with probability `patient_share` (1.0). The
   contexts are taken in turn (homopolymer, low_mappability, segdup, str, then again), so 8 units give two per
   context; each pick is a seeded window of that context the patient has not used yet. The base person must be
   reference (carry no variant of their own, per the 1000 Genomes calls) where the change goes: for a repeat
   indel only at the edited bases (the anchor and one unit; real indels often have neighbours), for an SNV
   window anywhere in the tract ± 20 bp. A window that fails is replaced by another of the same context; if
   none is left the unit is skipped and `design_report.md` notes it. Linked variants the base already carries
   are left out of the unit (they are the base's own allele). A unit is homozygous (on both chromosome
   copies) with probability `hom_share` (0.25), otherwise heterozygous on one seeded copy. The base's own catalogue
   alleles enter the truth (`natural`), and the patient type is recomputed from the final genotype.
   Probe sites (catalogue positions where the patient is reference) and, for decoys, sham sites are
   recorded for false alarms. Bases are unique within a round; there is no cross-round state.
4. **Render** (`render.py`). Real read pairs of the base from its 1000 Genomes CRAM (decoded with the
   pinned no-alt reference) over panel, homolog, control and stress regions; the haplotype planter
   assigns each pair to a haplotype by read-backed phasing on the base's het SNPs and writes the planned
   alleles into every read of the planned haplotype(s); deterministic downsampling to the planned depth;
   reads renamed and stripped; realigned with minimap2 2.28 `-ax sr` to the pinned GRCh38 no-alt set,
   fixmate, sort, markdup; the BAM's `@PG` lines are replaced by one fixed line. A control BAM (same
   reads, no edits) is rendered for QC only.
5. **QC** (`qc.py`): E1 every planted allele has ≥ `k_min_reads` supporting reads and a hom/hemi allele
   leaves ≤ 1 reference read (a stress allele that fails E1 is made unscored instead of failing the patient); E2 outside planted sites the patient's variant sites (read pileup) equal the
   control's; E3 insert size, MAPQ0, soft-clip and duplicate rates within `e3_max_relative_change`;
   E5 stress sites where the control shows a variant within 25 bp are unscored; E6 catalogue alleles the
   base's own reads carry but the truth lacks fail the patient when they could change the diagnosis.
   Failing patients are redesigned (`attempts.json`) up to `qc.max_attempts` times, then dropped.
   QC writes `private/eval.json`: per patient the unscorable sites, the probes excluded because the base's
   reads carry the allele, and the **clean stress windows** (no planted variant, no variant in the base's
   reads) used for false calls. Control BAMs are deleted.

```
DIR/
  task.json     call_mode standard, samples [{id P001, bam public/P001.bam, regions public/regions.bed, sex}], ...
  files.json
  public/       P<nnn>.bam(.bai) per patient; regions.bed = panel + control + stress windows (no names)
  private/      plans/, truth/ (per-patient VCF: UNIT, ROLE, STRATUM), regions/ (BEDs, controls.json), render/,
                qc.json, eval.json,
                stress_windows.json, attempts.json, design_report.md
```

Pinned inputs (`rd/component.py::PINS`, made once by `python3 -m niome.components.rd.prepare`): the
bundle (`samples.json`: 2,489 eligible 1000 Genomes bases, children of trios excluded;
`natural_genotypes.json`; `allele_populations.json`), the eight GIAB BEDs (seven stress lists, one
easy-region list) and the minimap2 short-read
index of the pinned reference (8.7 GB). Remote reads at build time come from the frozen 1000 Genomes
high-coverage release on its S3 mirror (CRAMs, genotype VCFs). A build of 2 patients takes about 13
minutes (about 5 of them for the stress picks).

### 4.2 Scoring (`rd/evaluate.py`)

Calls are PASS records, left-normalised; a unit is correct when every member has the exact genotype
(het 0/1, hom 1/1, hemizygous 1 or 1/1). Counts are `(patients, strata, 4)` with columns
`correct, total, solved, false_alarms`:

| row | meaning |
|---|---|
| `known_snv`, `known_indel`, `novel`, `structural`, `control` | planted units by kind |
| `hom_or_hemi` | causal units that are homozygous or hemizygous (counted again) |
| `natural` | catalogue alleles the base already carries: reported, not scored |
| `stress_homopolymer`, `stress_str`, `stress_segdup`, `stress_low_mappability` | stress units; `false_alarms` = clean stress windows of that context with any call (tract ± 25 bp) |
| `patient` | `total` 1, `solved`, `false_alarms` = calls of the catalogue allele at probe / sham sites |

```
recall(s)  = correct / total;   stress strata: correct / (total + false calls)
disease    = geomean over present disease strata of (eps + recall) / (1 + eps)          eps = 0.05
stress     = the same over present stress strata
allele     = disease, or (1 − stress_weight)·disease + stress_weight·stress              stress_weight = 0.3
solved     = a patient whose causal units are all correct and who has no false alarm (no-finding patients: no false alarm)
composite  = (0.5·allele + 0.5·solved rate) / (1 + lambda · false alarms per patient)     lambda = 1
```

Phase is not required (DeepVariant does not phase short reads). The patient is the bootstrap unit.

### 4.3 Params (`ComponentSpec.params` for `rd`)

| group | key | default |
|---|---|---|
| `design` | `n_patients` | 8 |
| | `type_mix` / `type_counts` | affected .55, carrier .15, null .15, decoy .15 / none |
| | `affected_recessive_mix` | hom .4, comphet .6 |
| | `novel_share`, `ancestry_mismatch_share` | 0.3, 0.1 |
| | `depth_band` | [8, 30] |
| | `controls_per_patient`, `sham_sites_per_decoy` | 2, 3 |
| | `gene_weights` | HBB 4, GBA1 5, CYP21A2 5, VWF 3, CFH 3 (others 1) |
| | `clean_controls`, `nonviable_homozygous` | true, [HBA_delSEA] |
| | `stress` | patient_share 1.0, per_patient 8, hom_share 0.25 |
| `controls` | `n_regions`, `min_bp`, `max_bp` | 4, 2000, 10000 |
| `stress` | `per_context`, `window_bp`, `min_edge_bp`, `sites` | 6, 2000, 300, population |
| `qc` | `k_min_reads`, `e1_min_alt_fraction_hom`, `e2_max_discordant_sites`, `e2_exclusion_bp`, `e3_max_relative_change`, `max_attempts` | 2, 0.9, 3, 300, 0.1, 3 |
| `scoring` | `stress_weight`, `false_alarm_lambda`, `eps` | 0.3, 1.0, 0.05 |

Miners build training tasks with the same generator and any seed: `niome-task --component rd --seed <any>`.
