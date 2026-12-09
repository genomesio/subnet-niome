"""The task component contract (see SKILL.md in this folder for the full protocol).

A component owns one task: it *builds* an evaluation task from a seed and its params, and it *evaluates*
call sets against the task's private truth. The subnet supplies the inputs (round seed, params from config),
runs DeepVariant on every model, and consumes the outputs (the task directory and a per-unit count array).

Task directory (the only layout the subnet reads):

    task.json     TaskJson below: component, version, protocol, params hash, call mode, samples
    files.json    ordered list of every file of the task (deterministic tar + digest)
    public/       what the models see (reads, regions)
    private/      truth and anything ``evaluate`` needs; never shown to a model

``EvalResult.counts`` has shape ``(units, ...)``. Axis 0 is the unit of independence (windows for ``sv``,
patients for ``rd``); the subnet sums over axis 0 and hands the total to ``score``, and the king bootstrap
resamples axis 0. The subnet never looks inside the other axes.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

CALL_MODES = ("anchored", "standard")
TASK_JSON, FILES_JSON = "task.json", "files.json"
# written by the subnet next to a built task; never part of it
SUBNET_FILES = {"source.json", FILES_JSON}


class ComponentError(RuntimeError):
    pass


@dataclass
class EvalResult:
    counts: np.ndarray                     # (units, ...): axis 0 is resampled by the bootstrap
    valid: bool = True
    error: str = ""
    output_hash: str = ""                  # hash of the normalised scored calls ("" = no calls); copy detection
    n_calls: int = 0
    detail: dict = field(default_factory=dict)   # informational (reports), never used for decisions


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def params_sha256(params: dict) -> str:
    return hashlib.sha256(canonical(params).encode()).hexdigest()


class TaskComponent:
    """Base class. Subclasses set ``name`` and ``version`` and implement every method that raises here.

    Rules (checked by ``conformance.py``):
      * ``build`` uses nothing but ``seed`` and ``params``: no wall clock, no unseeded randomness, no host
        ordering. Network reads are allowed if what they read is pinned (URL of a frozen release, sha256).
      * ``score(t)`` equals ``score_batch(t[None])[0]`` and lies in [0, 1].
      * ``evaluate`` never raises on a bad call set: it returns ``valid=False`` with zeroed counts.
    """
    name: str = ""
    version: str = ""

    # ---- params -------------------------------------------------------------------------------
    def defaults(self) -> dict:
        """Every param with its default value (JSON-serialisable)."""
        raise NotImplementedError

    def params(self, overrides: Optional[dict] = None) -> dict:
        """Defaults updated with ``overrides``, merged recursively; unknown keys are refused (a dict whose default is
        empty, such as rd ``design.type_counts``, is replaced as a whole)."""
        def merge(base: dict, over: dict, path: str):
            for k, v in over.items():
                if k not in base:
                    raise ComponentError(f"{self.name}: unknown param {path + k!r}")
                if isinstance(base[k], dict) and base[k] and isinstance(v, dict):
                    merge(base[k], v, f"{path}{k}.")      # nested groups merge key by key
                else:
                    base[k] = v                            # values, lists and free-form ({} default) maps replace
        out = json.loads(canonical(self.defaults()))
        merge(out, overrides or {}, "")
        return json.loads(canonical(out))

    def fingerprint(self, params: dict) -> dict:
        """Everything that decides the task and the scores: component version, params, pinned inputs."""
        return {"component": self.name, "version": self.version, "params": params}

    # ---- resources ----------------------------------------------------------------------------
    def verify_resources(self, params: dict, log=print) -> None:
        """Raise ComponentError unless every pinned input and tool is present with the pinned hash/version."""
        raise NotImplementedError

    def reference(self, params: dict) -> str:
        """Host path of the FASTA the task's reads are aligned to (DeepVariant calls against it)."""
        raise NotImplementedError

    # ---- the two jobs -------------------------------------------------------------------------
    def build(self, seed: str, out_dir: str, params: dict, log=print) -> None:
        raise NotImplementedError

    def evaluate(self, task_dir: str, calls: dict[str, Optional[str]], params: dict) -> EvalResult:
        """``calls``: sample id (task.json) -> bgzipped VCF path, or None when the model produced nothing."""
        raise NotImplementedError

    def score(self, totals: np.ndarray, params: dict) -> tuple[float, dict]:
        """counts summed over axis 0 -> (composite in [0, 1], named components for reports)."""
        raise NotImplementedError

    def score_batch(self, totals: np.ndarray, params: dict) -> np.ndarray:
        """(R, ...) resampled totals -> (R,) composites; must agree with ``score``."""
        raise NotImplementedError

    def perfect_calls(self, task_dir: str) -> Optional[dict[str, str]]:
        """Optional (conformance): sample id -> a VCF equal to the truth, which must score the maximum."""
        return None

    def empty_counts(self, task_dir: str, params: dict) -> np.ndarray:
        """Counts of a model that called nothing (used when DeepVariant fails on a model)."""
        return self.evaluate(task_dir, {s["id"]: None for s in read_task(task_dir)["samples"]}, params).counts


# ---------------------------------------------------------------------------------------- task.json

def write_task_json(out_dir: str, component: TaskComponent, params: dict, protocol: int, call_mode: str,
                    samples: list[dict], call_options: Optional[dict] = None, **extra) -> dict:
    """Write the outer task.json. ``samples``: [{id, bam, regions, sex?, candidates?}], paths relative to the
    task directory (``bam``/``regions`` under public/, ``candidates`` under private/)."""
    doc = {"component": component.name, "version": component.version, "protocol": protocol,
           "params": params, "params_sha256": params_sha256(params), "call_mode": call_mode,
           "call_options": call_options or {}, "samples": samples, **extra}
    check_task_json(doc, out_dir)
    with open(os.path.join(out_dir, TASK_JSON), "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    return doc


def check_task_json(doc: dict, task_dir: Optional[str] = None) -> None:
    for k in ("component", "version", "protocol", "params", "params_sha256", "call_mode", "samples"):
        if k not in doc:
            raise ComponentError(f"task.json lacks {k!r}")
    if params_sha256(doc["params"]) != doc["params_sha256"]:
        raise ComponentError("task.json params do not match params_sha256")
    if doc["call_mode"] not in CALL_MODES:
        raise ComponentError(f"task.json call_mode {doc['call_mode']!r} not in {CALL_MODES}")
    ids = [s.get("id") for s in doc["samples"]]
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i.isidentifier() for i in ids):
        raise ComponentError("task.json samples need unique identifier-like ids")
    for s in doc["samples"]:
        if not s.get("bam", "").startswith("public/") or not s.get("regions", "").startswith("public/"):
            raise ComponentError(f"sample {s.get('id')}: bam and regions must be under public/")
        if s.get("sex") not in (None, "male", "female"):
            raise ComponentError(f"sample {s['id']}: sex must be male, female or absent")
        if doc["call_mode"] == "anchored" and not s.get("candidates", "").startswith("private/"):
            raise ComponentError(f"sample {s['id']}: anchored mode needs private/ candidates")
        if task_dir:
            for k in ("bam", "regions", "candidates"):
                if s.get(k) and not os.path.exists(os.path.join(task_dir, s[k])):
                    raise ComponentError(f"sample {s['id']}: {s[k]} missing")


def read_task(task_dir: str) -> dict:
    with open(os.path.join(task_dir, TASK_JSON)) as fh:
        return json.load(fh)


def task_files(task_dir: str) -> list[str]:
    """Every file of a task (relative, sorted), the subnet's own files excepted."""
    out = []
    for root, _, files in os.walk(task_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), task_dir)
            if rel not in SUBNET_FILES:
                out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def write_files_json(task_dir: str) -> list[str]:
    files = task_files(task_dir)
    with open(os.path.join(task_dir, FILES_JSON), "w") as fh:
        json.dump(files, fh, indent=0)
    return files


# ---------------------------------------------------------------------------------------- bootstrap

def paired_bootstrap(a: np.ndarray, b: np.ndarray, reps: int, rng: np.random.Generator,
                     score_batch: Callable[[np.ndarray], np.ndarray], alpha: float = 0.05,
                     score: Optional[Callable[[np.ndarray], float]] = None):
    """Resample axis 0 (units) jointly for both models. Returns (observed diff a-b, lower CI, upper CI,
    P(diff <= 0)). ``score`` (default: score_batch on one row) gives the observed difference."""
    if a.shape != b.shape:
        raise ComponentError(f"paired counts differ in shape: {a.shape} vs {b.shape}")
    U = a.shape[0]
    idx = rng.integers(0, U, size=(reps, U))
    d = score_batch(a[idx].sum(1)) - score_batch(b[idx].sum(1))
    one = score or (lambda t: float(score_batch(t[None])[0]))
    obs = one(a.sum(0)) - one(b.sum(0))
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(obs), float(lo), float(hi), float((d <= 0).mean())
