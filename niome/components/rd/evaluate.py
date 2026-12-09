"""Score one model's calls on an rd task (uc04sim evaluate.py, as per-patient counts).

Per patient (axis 0 of the counts, resampled by the bootstrap) a (STRATA, 4) block; columns
``correct, total, solved, false_alarms``:

  known_snv known_indel novel structural control  one row each: correct units / scored units (genotype-exact; a
                                                  haplotype counts only if every member is right)
  hom_or_hemi                                     causal units with a homozygous or hemizygous genotype (again)
  natural                                         catalogue alleles the base already carries: reported, not scored
  stress_<context>                                planted stress units; column 3 counts *clean* stress windows of
                                                  that context (no planted variant, no variant in the base's own
                                                  reads) where the model made a call: a false call
  patient                                         column 1 = 1, column 2 = solved, column 3 = false alarms at
                                                  probe and sham sites (catalogue alleles the patient lacks)

A patient is solved when every causal unit is correct and there is no false alarm (a no-finding patient: no
false alarm). Phase is not required: DeepVariant does not phase short reads.

score (``composite``):
  disease  = geometric mean of (EPS + recall) / (1 + EPS) over the disease strata present
  stress   = the same over the stress strata, recall = correct / (total + false calls)
  allele   = disease, or (1 - stress_weight) * disease + stress_weight * stress when stress strata are present
  final    = (0.5 * allele + 0.5 * solved rate) / (1 + lambda * false alarms per patient)
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np

STRESS = ("stress_homopolymer", "stress_str", "stress_segdup", "stress_low_mappability")
DISEASE = ("known_snv", "known_indel", "novel", "structural", "control", "hom_or_hemi")
STRATA = DISEASE + ("natural",) + STRESS + ("patient",)
IDX = {s: i for i, s in enumerate(STRATA)}
COLS = ("correct", "total", "solved", "false_alarms")
SV_MIN_LEN, SV_SLACK = 50, 1000


class BadVCF(ValueError):
    pass


def left_norm(fa, chrom, pos, ref, alt):
    """Trim shared bases and left-align an indel (pos 1-based)."""
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    if len(ref) == len(alt):
        return chrom, pos, ref, alt
    while pos > 1 and ref[-1] == alt[-1]:
        b = fa.fetch(chrom, pos - 2, pos - 1).upper()
        ref, alt, pos = b + ref[:-1], b + alt[:-1], pos - 1
    return chrom, pos, ref, alt


def read_vcf(path, fa, pass_only: bool) -> dict:
    """{normalised key: {gt, dose, ploidy, info, id}} for every non-reference allele. Raises BadVCF."""
    op = gzip.open if str(path).endswith(".gz") else open
    out = {}
    try:
        with op(path, "rt") as fh:
            for l in fh:
                if l.startswith("#"):
                    continue
                f = l.rstrip("\n").split("\t")
                if len(f) < 10:
                    raise BadVCF("VCF record with fewer than 10 columns")
                if pass_only and f[6] not in ("PASS", "."):
                    continue
                fmt, smp = f[8].split(":"), f[9].split(":")
                if "GT" not in fmt or fmt.index("GT") >= len(smp):
                    continue
                gt = smp[fmt.index("GT")].replace("|", "/")
                alleles = [f[3].upper()] + f[4].upper().split(",")
                idx = [int(x) for x in gt.split("/") if x not in (".", "")]
                if any(i >= len(alleles) for i in idx):
                    raise BadVCF(f"GT {gt} refers to a missing allele")
                info = dict(x.split("=", 1) if "=" in x else (x, True) for x in f[7].split(";"))
                for ai in sorted(set(i for i in idx if i > 0)):
                    alt = alleles[ai]
                    if alt.startswith("<"):
                        if not alt.startswith("<DEL") or "END" not in info:
                            continue
                        key = ("SV", f[0], int(f[1]) + 1, int(info["END"]))
                    elif alt == "*":
                        continue
                    elif len(alleles[0]) - len(alt) >= SV_MIN_LEN:
                        key = ("SV", f[0], int(f[1]) + len(alt), int(f[1]) + len(alleles[0]) - 1)
                    else:
                        key = left_norm(fa, f[0], int(f[1]), alleles[0], alt)
                    out[key] = {"gt": gt, "dose": sum(1 for i in idx if i == ai), "ploidy": len(idx),
                                "info": f[7], "id": f[2]}
    except (OSError, EOFError, UnicodeDecodeError, ValueError, KeyError) as e:
        if isinstance(e, BadVCF):
            raise
        raise BadVCF(f"{type(e).__name__}: {e}") from None
    return out


def find_call(calls, key):
    if key[0] != "SV":
        return calls.get(key)
    best, size = None, key[3] - key[2] + 1
    for k, c in calls.items():
        if k[0] != "SV" or k[1] != key[1]:
            continue
        if abs(k[2] - key[2]) <= SV_SLACK and abs(k[3] - key[3]) <= SV_SLACK and 0.8 <= (k[3] - k[2] + 1) / size <= 1.25:
            d = abs(k[2] - key[2]) + abs(k[3] - key[3])
            if best is None or d < best[0]:
                best = (d, c)
    return best[1] if best else None


def gt_ok(truth_gt, call) -> bool:
    if call is None:
        return False
    if truth_gt == "1":
        return call["dose"] >= 1 and (call["ploidy"] == 1 or call["dose"] == 2)
    if truth_gt == "1/1":
        return call["dose"] == 2
    return call["dose"] == 1 and call["ploidy"] == 2


def load_truth(path, fa, unscorable) -> dict:
    truth = {}
    for key, v in read_vcf(path, fa, pass_only=False).items():
        if v["id"] in unscorable:
            continue
        info = dict(x.split("=", 1) for x in v["info"].split(";"))
        truth[key] = {"unit": info["UNIT"], "role": info["ROLE"], "stratum": info["STRATUM"], "gt": v["gt"]}
    return truth


def patient_counts(plan: dict, truth: dict, meta: dict, calls: dict, fa, catalogue: dict) -> tuple[np.ndarray, dict]:
    c = np.zeros((len(STRATA), len(COLS)), np.int64)
    by_unit = {}
    for key, t in truth.items():
        by_unit.setdefault(t["unit"], []).append((key, t))
    causal_ok, units = [], {}
    for unit, members in sorted(by_unit.items()):
        t0 = members[0][1]
        ok = all(gt_ok(t["gt"], find_call(calls, k)) for k, t in members)
        if t0["role"] == "background_pathogenic":
            stratum = "natural"
        elif t0["stratum"] in ("novel", "control") or t0["stratum"].startswith("stress_"):
            stratum = t0["stratum"]
        elif any(k[0] == "SV" for k, _ in members):
            stratum = "structural"
        elif any(len(k[2]) != len(k[3]) for k, _ in members):
            stratum = "known_indel"
        else:
            stratum = "known_snv"
        c[IDX[stratum], 0] += ok
        c[IDX[stratum], 1] += 1
        if t0["role"] == "causal":
            causal_ok.append(ok)
            if t0["gt"] in ("1/1", "1"):
                c[IDX["hom_or_hemi"], 0] += ok
                c[IDX["hom_or_hemi"], 1] += 1
        units[unit] = ok
    excluded = set(meta.get("excluded_probes", ()))
    fps = []
    for pr in plan["probes"] + plan.get("sham_sites", []):
        if pr["allele_id"] in excluded:
            continue
        row = catalogue.get(pr["allele_id"])
        if row is not None and not row["alt"].startswith("<"):
            hit = left_norm(fa, row["chrom"], int(row["pos"]), row["ref"].upper(), row["alt"].upper()) in calls
        else:
            hit = any(k[1] == pr["chrom"] and k[2] == pr["pos"] if k[0] == "SV" else
                      (k[0] == pr["chrom"] and k[1] == pr["pos"]) for k in calls)
        if hit:
            fps.append(pr["allele_id"])
    false_calls = []
    for w in meta.get("clean_stress", ()):
        if any((k[1] if k[0] == "SV" else k[0]) == w["chrom"] and
               w["start"] <= (k[2] if k[0] == "SV" else k[1]) <= w["end"] for k in calls):
            c[IDX["stress_" + w["context"]], 3] += 1
            false_calls.append(w["name"])
    solved = (not fps) if plan["final_type"] == "null" else (all(causal_ok) and not fps)
    c[IDX["patient"]] = (0, 1, int(solved), len(fps))
    return c, {"solved": bool(solved), "false_alarms": fps, "stress_false_calls": false_calls, "units": units}


def output_hash(all_calls: dict[str, dict]) -> str:
    rows = sorted((pid, [str(x) for x in k], v["dose"], v["ploidy"]) for pid, calls in all_calls.items()
                  for k, v in calls.items())
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest() if rows else ""


# ------------------------------------------------------------------------------------------- score

def composite_batch(t: np.ndarray, scoring: dict) -> np.ndarray:
    """t: (R, STRATA, 4) totals -> (R,) final scores in [0, 1]."""
    t = np.asarray(t, dtype=np.float64)
    eps, w, lam = scoring["eps"], scoring["stress_weight"], scoring["false_alarm_lambda"]

    def gm(correct, denom):
        present = denom > 0
        r = np.where(present, correct / np.maximum(denom, 1), 0.0)
        n = present.sum(-1)
        s = np.where(present, np.log(eps + r), 0.0).sum(-1)
        return np.where(n > 0, np.exp(s / np.maximum(n, 1)) / (1 + eps), np.nan)

    d = [IDX[s] for s in DISEASE]
    st = [IDX[s] for s in STRESS]
    disease = np.nan_to_num(gm(t[:, d, 0], t[:, d, 1]), nan=0.0)
    stress = gm(t[:, st, 0], t[:, st, 1] + t[:, st, 3])
    allele = np.where(np.isnan(stress), disease, (1 - w) * disease + w * np.nan_to_num(stress))
    p = t[:, IDX["patient"]]
    n = np.maximum(p[:, 1], 1)
    final = (0.5 * allele + 0.5 * p[:, 2] / n) / (1 + lam * p[:, 3] / n)
    return np.clip(final, 0.0, 1.0)


def composite(t: np.ndarray, scoring: dict) -> tuple[float, dict]:
    t = np.asarray(t)
    s = float(composite_batch(t[None], scoring)[0])
    p = t[IDX["patient"]]
    recall = {}
    for name in DISEASE + ("natural",) + STRESS:
        c, tot, fa = t[IDX[name], 0], t[IDX[name], 1], t[IDX[name], 3]
        if tot + fa > 0:
            recall[name] = float(c / (tot + fa))
    comps = {"solved_rate": float(p[2] / max(p[1], 1)), "false_alarms_per_patient": float(p[3] / max(p[1], 1)),
             "patients": int(p[1]), **{f"recall_{k}": v for k, v in recall.items()}}
    return s, comps


def summary(t: np.ndarray) -> dict:
    return {s: {c: int(t[IDX[s], j]) for j, c in enumerate(COLS) if s == "patient" or j != 2}
            for s in STRATA if t[IDX[s]].any()}


def calls_of(path: Optional[str], fa) -> dict:
    return read_vcf(path, fa, pass_only=True) if path and Path(path).exists() else {}
