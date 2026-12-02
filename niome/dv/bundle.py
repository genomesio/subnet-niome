""".dvw model bundle: a fine-tuned DeepVariant WGS checkpoint as plain tensors, nothing executable.

Layout (deterministic zip, stored, fixed timestamps):
    manifest.json   {"format": "dvw/1", "base": "deepvariant-1.10.0-wgs", "name": ..., "dtype": "float32",
                     "notes": ...}
    weights.npz     every one of the 378 InceptionV3 tensors, exact base names and shapes, numpy
                    .npy members (allow_pickle never used)

Validation runs host-side with numpy only. The validator rebuilds the network from DeepVariant's own
code in the pinned image and only assigns these tensors, so a bundle cannot carry code or a graph.
The model hash a miner commits is the sha256 of the .dvw file bytes (``DVModel.file_sha256``): exactly
the file that was sealed, and exactly the file published if it is crowned. The canonical tensor digest
(``DVModel.sha256``: sorted names + shapes + <f4 bytes) identifies the weights themselves, so duplicate
detection is not fooled by re-zipping, renaming the manifest or float16/float32 storage of the same values.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_spec.json")
FORMAT = "dvw/1"
MAX_BUNDLE_BYTES = 128 * 1024 * 1024
MAX_UNCOMPRESSED = 192 * 1024 * 1024
MAX_ABS_WEIGHT = 100.0
MIN_MOVING_VARIANCE = 1e-8
MAX_TENSOR_REL_DELTA = 1.0          # per-tensor ||w-base||/||base|| (fine-tunes measured <= 0.12)
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


class BundleError(ValueError):
    pass


def load_spec() -> dict:
    with open(SPEC_PATH) as fh:
        return json.load(fh)


SPEC = load_spec()
TENSORS: list[tuple[str, tuple]] = [(n, tuple(s)) for n, s in SPEC["tensors"]]
SHAPES = dict(TENSORS)


def canonical_digest(weights: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name, shape in TENSORS:
        a = np.ascontiguousarray(weights[name], dtype="<f4")
        h.update(name.encode() + b"\0" + json.dumps(list(shape)).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class DVModel:
    weights: dict[str, np.ndarray]
    manifest: dict
    sha256: str                      # canonical tensor digest (weight identity, dedupe / copy checks)
    file_sha256: str = ""            # sha256 of the .dvw bytes == the committed model hash
    size: int = 0
    stats: dict = field(default_factory=dict)

    def save_npz(self, path: str) -> str:
        tmp = path + ".tmp.npz"
        np.savez(tmp, **{n: self.weights[n] for n, _ in TENSORS})
        os.replace(tmp, path)
        return path


def _zinfo(name: str) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(name, ZIP_TIME)
    zi.compress_type = zipfile.ZIP_STORED
    zi.external_attr = 0o644 << 16
    return zi


def pack(weights: dict[str, np.ndarray], name: str = "", notes: str = "", dtype: str = "float32") -> bytes:
    if dtype not in ("float32", "float16"):
        raise BundleError("dtype must be float32 or float16")
    missing = [n for n, _ in TENSORS if n not in weights]
    if missing:
        raise BundleError(f"missing {len(missing)} tensors, e.g. {missing[:3]}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        man = {"format": FORMAT, "base": SPEC["base"], "name": str(name)[:64], "dtype": dtype, "notes": str(notes)[:512]}
        zf.writestr(_zinfo("manifest.json"), json.dumps(man, sort_keys=True))
        nb = io.BytesIO()
        with zipfile.ZipFile(nb, "w") as nz:
            for n, _ in TENSORS:
                a = io.BytesIO()
                np.lib.format.write_array(a, np.ascontiguousarray(weights[n], dtype=np.dtype(dtype).newbyteorder("<")),
                                          allow_pickle=False)
                nz.writestr(_zinfo(n + ".npy"), a.getvalue())
        zf.writestr(_zinfo("weights.npz"), nb.getvalue())
    return buf.getvalue()


def _members(zf: zipfile.ZipFile, allowed: Optional[set], budget: int) -> dict[str, bytes]:
    out, total = {}, 0
    infos = zf.infolist()
    if len(infos) > 1024:
        raise BundleError("too many zip members")
    for zi in infos:
        n = zi.filename
        if n in out or n.startswith("/") or ".." in n.split("/") or "\\" in n or "\0" in n or zi.is_dir():
            raise BundleError(f"bad zip member {n!r}")
        if allowed is not None and n not in allowed:
            raise BundleError(f"unexpected zip member {n!r}")
        if zi.flag_bits & 0x1:
            raise BundleError("encrypted zip member")
        if zi.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise BundleError("unsupported compression")
        total += zi.file_size
        if zi.file_size > budget or total > budget:
            raise BundleError("bundle expands beyond the size limit")
        with zf.open(zi) as fh:
            data = fh.read(zi.file_size + 1)
        if len(data) != zi.file_size:
            raise BundleError("zip member size mismatch")
        out[n] = data
    return out


def _read_npy(data: bytes, name: str) -> np.ndarray:
    try:
        a = np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise BundleError(f"{name}: not a plain .npy array ({type(e).__name__})") from None
    if a.dtype not in (np.dtype("<f4"), np.dtype("<f2")):
        raise BundleError(f"{name}: dtype {a.dtype} (need little-endian float32 or float16)")
    return a.astype(np.float32)


def load(data: bytes, base: Optional[dict[str, np.ndarray]] = None) -> DVModel:
    """Parse and validate a .dvw. With ``base`` the per-tensor delta cap and delta stats apply."""
    try:
        return _load(data, base)
    except BundleError:
        raise
    except (zipfile.BadZipFile, ValueError, KeyError, TypeError, OverflowError, EOFError, RecursionError,
            MemoryError) as e:
        raise BundleError(f"malformed bundle: {type(e).__name__}") from None


def _load(data: bytes, base) -> DVModel:
    if len(data) > MAX_BUNDLE_BYTES:
        raise BundleError(f"bundle is {len(data)} bytes (max {MAX_BUNDLE_BYTES})")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        top = _members(zf, {"manifest.json", "weights.npz"}, MAX_UNCOMPRESSED)
    if set(top) != {"manifest.json", "weights.npz"}:
        raise BundleError("bundle needs manifest.json and weights.npz")
    man = json.loads(top["manifest.json"].decode("utf-8"))
    if not isinstance(man, dict) or man.get("format") != FORMAT or man.get("base") != SPEC["base"]:
        raise BundleError(f"manifest must say format={FORMAT} base={SPEC['base']}")
    with zipfile.ZipFile(io.BytesIO(top["weights.npz"])) as nz:
        mem = _members(nz, {n + ".npy" for n in SHAPES}, MAX_UNCOMPRESSED)
    if len(mem) != len(SHAPES):
        raise BundleError(f"weights.npz has {len(mem)} tensors, need all {len(SHAPES)}")
    w = {}
    for n, shape in TENSORS:
        a = _read_npy(mem[n + ".npy"], n)
        if tuple(a.shape) != shape:
            raise BundleError(f"{n}: shape {tuple(a.shape)} != {shape}")
        if not np.isfinite(a).all():
            raise BundleError(f"{n}: non-finite values")
        if float(np.abs(a).max(initial=0.0)) > MAX_ABS_WEIGHT:
            raise BundleError(f"{n}: |w| exceeds {MAX_ABS_WEIGHT}")
        if n.endswith("moving_variance") and float(a.min()) <= MIN_MOVING_VARIANCE:
            raise BundleError(f"{n}: moving_variance must be > {MIN_MOVING_VARIANCE}")
        w[n] = a
    m = DVModel(w, man, canonical_digest(w), hashlib.sha256(data).hexdigest(), len(data))
    if base is not None:
        m.stats = delta_stats(w, base)
        if m.stats["max_tensor_rel"] > MAX_TENSOR_REL_DELTA:
            raise BundleError(f"tensor {m.stats['max_tensor']} moved {m.stats['max_tensor_rel']:.2f}x its base norm "
                              f"(max {MAX_TENSOR_REL_DELTA}); submissions must be fine-tunes of the base")
    return m


def delta_stats(w: dict, base: dict) -> dict:
    num = den = 0.0
    worst, worst_n = 0.0, ""
    for n, _ in TENSORS:
        d = float(np.square(w[n].astype(np.float64) - base[n]).sum())
        b = float(np.square(base[n].astype(np.float64)).sum())
        num += d
        den += b
        r = (d / b) ** 0.5 if b > 0 else (0.0 if d == 0 else float("inf"))
        if r > worst:
            worst, worst_n = r, n
    return {"global_rel": (num / den) ** 0.5 if den else 0.0, "max_tensor_rel": worst, "max_tensor": worst_n}


def delta_cosine(a: dict, b: dict, base: dict) -> float:
    """Cosine between (a - base) and (b - base) over all tensors: ~1 means b is a re-perturbation of a."""
    dot = na = nb = 0.0
    for n, _ in TENSORS:
        da = (a[n].astype(np.float64) - base[n]).ravel()
        db = (b[n].astype(np.float64) - base[n]).ravel()
        dot += float(da @ db)
        na += float(da @ da)
        nb += float(db @ db)
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb) ** 0.5


def load_npz_weights(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        w = {n: z[n].astype(np.float32) for n in z.files}
    missing = [n for n in SHAPES if n not in w]
    if missing:
        raise BundleError(f"{path}: missing {len(missing)} tensors")
    return {n: w[n] for n in SHAPES}


def base_weights(path: str) -> dict[str, np.ndarray]:
    w = load_npz_weights(path)
    if canonical_digest(w) != SPEC["base_digest"]:
        raise BundleError(f"{path} is not the pinned DeepVariant base (digest mismatch)")
    return w


SKETCH_SIZE = 1 << 20


def _sketch_index() -> list[tuple[str, np.ndarray]]:
    """Fixed, seeded coordinate sample (~1M of 21.8M), proportional to tensor size."""
    total = sum(int(np.prod(s)) for _, s in TENSORS)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(b"niome/dvw/sketch").digest()[:8], "big"))
    out = []
    for n, s in TENSORS:
        size = int(np.prod(s))
        k = min(size, max(1, round(SKETCH_SIZE * size / total)))
        out.append((n, np.sort(rng.choice(size, k, replace=False))))
    return out


_IDX: list = []


def delta_sketch(w: dict, base: dict) -> np.ndarray:
    """Sampled (w - base) coordinates, normalised per tensor by the base tensor's RMS so that every
    layer counts in proportion to how far it moved, not to its raw scale."""
    if not _IDX:
        _IDX.extend(_sketch_index())
    parts = []
    for n, idx in _IDX:
        b = base[n].ravel()
        rms = float(np.sqrt(np.mean(np.square(b, dtype=np.float64)))) or 1.0
        parts.append(((w[n].ravel()[idx] - b[idx]) / rms).astype(np.float32))
    return np.concatenate(parts)


def sketch_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(a @ a), float(b @ b)
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return float(a @ b) / (na * nb) ** 0.5
