# Scoring

This page covers the `sv` component's matcher. The `rd` component's genotype-exact per-patient scoring is
in [benchmark.md](benchmark.md) §4.2.

## Matching (`niome/components/sv/scoring/matcher.py`)

A dependency-free re-implementation of `truvari bench` with `--pctseq 0 --pick single --dup-to-ins`.

| rule | value |
|---|---|
| truth size filter | ≥ `sizemin` 50 bp, ≤ 100 kb |
| call size filter | ≥ `sizefilt` 30 bp; unmatched calls < 50 bp are not FPs |
| include | the entry lies within one confident interval (truvari `coords_within`, INS end exclusive) |
| candidate pair | same type (DUP = INS), within `refdist` 500 bp, size similarity ≥ 0.7, reciprocal overlap ≥ `pctovl` 0 |
| pair score | (sizesim + reciprocal overlap with INS inflated by ±size/2) / 3 · 100 |
| assignment | greedy one-to-one by (score desc, \|Δstart\|, \|Δend\|) within truvari-style chunks |
| genotype | correct iff the count of ALT alleles is equal (0/1 vs 1/1) |
| FILTER | only `PASS` / `.` calls are scored |

Cross-check: on Delly 1.3.3 calls vs HG002 Q100 V1.1 chr20, the matcher reproduces
truvari 5.5 exactly: TP 67, FP 28, FN 736, GT concordance 0.9254. This is
`tests/test_scoring.py::test_matches_truvari_delly_chr20`.

## Strata

Truth SVs are labelled for recall, and calls are labelled for precision (the truvari
convention).
- **type × size**: {DEL, INS, INV} × {50–300, 300–1k, 1k–5k, ≥5k}. There are 12 bins;
  a bin counts toward the macro average once it contains truth or calls (FPs in a bin with no truth score F1 0).
- **rare**: within 500 bp of a Mendelian gene body (HPO, 4,817 genes) or a ClinVar P/LP
  SV breakpoint.
- **difficult**: within 100 bp of the GIAB v3.5 all-difficult union.

## Composite

```
E(s)      = max(0, 1 − (FN + FP) / truth)      genotype-strict counts
composite = 0.55 · macro_E(type×size) + 0.30 · E(rare) + 0.15 · E(difficult)
```

Genotype-strict: a TP whose genotype is wrong counts as both an FN and an FP. Every error costs
1/truth of a component, clamped at 0 (since protocol v4; earlier protocols used F1). Invalid output scores 0.

## Dethroning

Counts are kept per window (`counts[window, stratum, 6]`). The challenger with the
highest composite (ties: the defending king first, then earliest first-seen block) replaces the king iff:

```
composite(challenger) − composite(king) ≥ margin (0.05)
AND  the 2.5% quantile of the paired window-bootstrap difference > 0
```

The bootstrap RNG is seeded from the task seed, so every validator gets the same decision.

## Inference determinism
Candidates are generated once per task (`genome/discover.py`, imported into `make_examples`) and shared by every model. Each
model runs `call_variants` from the same pinned image with `TF_ENABLE_ONEDNN_OPTS=0`, fixed thread
counts and batch 32, so validators on the same CPU class produce identical VCFs. Validators on
different CPU classes can differ in the last bits of a genotype likelihood. The bootstrap margin
(0.05) is far above that level of noise.

See also the [docs index](README.md).
