"""Helpers that run INSIDE the pinned DeepVariant image (its python + TensorFlow). No niome imports.

    python3 dvtools.py export-base OUT.npz                 # stock WGS saved model -> npz (keras names)
    python3 dvtools.py npz2ckpt WEIGHTS.npz CKPT_DIR       # npz -> keras checkpoint call_variants can load
    python3 dvtools.py filter IN.tfrecord.gz OUT.tfrecord.gz MIN_LEN   # keep SV-sized candidate sites
    python3 dvtools.py finetune ...                        # see finetune()
"""
import json
import os
import sys

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
DV_ZIP = "/opt/deepvariant/bin/call_variants.zip"


def _runfiles() -> str:
    """DeepVariant's python sources (keras_modeling, nucleus protos) ship only inside the image's
    py_binary zips. Unpack call_variants.zip once to /opt/dvrun (or /tmp/dvrun) and reuse it."""
    if os.environ.get("DV_RUNFILES"):
        return os.environ["DV_RUNFILES"]
    bases = ("/opt/dvrun", "/tmp/dvrun")
    for base in bases:
        rf = os.path.join(base, "runfiles")
        if os.path.isdir(os.path.join(rf, "com_google_deepvariant", "third_party")):
            return rf
    import shutil
    import zipfile
    for base in bases:
        part = base + ".part"
        try:
            shutil.rmtree(part, ignore_errors=True)
            with zipfile.ZipFile(DV_ZIP) as z:
                z.extractall(part)
            shutil.rmtree(base, ignore_errors=True)
            os.rename(part, base)
            return os.path.join(base, "runfiles")
        except OSError:
            shutil.rmtree(part, ignore_errors=True)
    raise SystemExit(f"cannot unpack {DV_ZIP} to {' or '.join(bases)}; set DV_RUNFILES")


RUNFILES = _runfiles()
sys.path[:0] = [RUNFILES, os.path.join(RUNFILES, "com_google_deepvariant")]

SHAPE = [100, 221, 7]
BASE_MODEL = "/opt/models/wgs"


def _model():
    from deepvariant import keras_modeling
    return keras_modeling.inceptionv3(SHAPE, init_backbone_with_imagenet=False)


def _key(v):
    n = v.name
    return n[:-2] if n.endswith(":0") else n


def export_base(out):
    import numpy as np
    import tensorflow as tf
    loaded = tf.saved_model.load(BASE_MODEL)
    vs = {_key(v): v.numpy() for v in loaded.variables}
    m = _model()
    names = [_key(w) for w in m.weights]
    missing = [n for n in names if n not in vs]
    if missing:
        raise SystemExit(f"saved model lacks {len(missing)} keras weights, e.g. {missing[:3]}")
    np.savez(out, **{n: vs[n].astype(np.float32) for n in names})
    print(json.dumps({"tensors": len(names), "params": int(sum(vs[n].size for n in names))}))


def npz2ckpt(npz, ckpt_dir):
    import numpy as np
    m = _model()
    _load_npz(m, npz)
    os.makedirs(ckpt_dir, exist_ok=True)
    m.save_weights(os.path.join(ckpt_dir, "model"))
    with open(os.path.join(BASE_MODEL, "model.example_info.json")) as fh:
        info = json.load(fh)
    with open(os.path.join(ckpt_dir, "model.example_info.json"), "w") as fh:
        json.dump(info, fh)
    print("ckpt", os.path.join(ckpt_dir, "model"))


def _variant(example):
    from third_party.nucleus.protos import variants_pb2
    v = variants_pb2.Variant()
    v.ParseFromString(example.features.feature["variant/encoded"].bytes_list.value[0])
    return v


def filter_examples(src, dst, min_len):
    """Keep every example of a candidate site whose REF/ALT length difference is >= min_len for any ALT.
    Whole sites are kept, so multi-allelic genotyping in postprocess_variants is unchanged."""
    import tensorflow as tf
    min_len = int(min_len)
    opts = tf.io.TFRecordOptions(compression_type="GZIP")
    n_in = n_out = 0
    with tf.io.TFRecordWriter(dst, opts) as w:
        for rec in tf.data.TFRecordDataset([src], compression_type="GZIP"):
            n_in += 1
            ex = tf.train.Example()
            ex.ParseFromString(rec.numpy())
            v = _variant(ex)
            if any(abs(len(a) - len(v.reference_bases)) >= min_len for a in v.alternate_bases):
                w.write(rec.numpy())
                n_out += 1
    print(json.dumps({"examples_in": n_in, "examples_out": n_out}))


def _load_npz(m, npz):
    import numpy as np
    z = np.load(npz, allow_pickle=False)
    for w in m.weights:
        a = z[_key(w)]
        if tuple(a.shape) != tuple(w.shape):
            raise SystemExit(f"{_key(w)}: shape {a.shape} != {tuple(w.shape)}")
        w.assign(a.astype(np.float32))


def _save_npz(m, out):
    import numpy as np
    np.savez(out, **{_key(w): w.numpy().astype(np.float32) for w in m.weights})


def finetune(examples, init_npz, out_npz, steps="200", lr="1e-4", batch="8", min_len="30", seed="0",
             train_from="mixed9"):
    """Fine-tune DeepVariant on labeled examples (make_examples --mode training), keeping only
    SV-sized candidates (|len(REF)-len(ALT)| >= min_len). ``examples`` is a comma-separated list of
    tfrecord.gz files. SGD+momentum, small batches; layers up to ``train_from`` (an InceptionV3 block
    name, e.g. mixed9) stay frozen, BatchNorm statistics are never updated. Every weight -- trained or
    not -- is written out, so the result is always a full DeepVariant checkpoint."""
    import numpy as np
    import tensorflow as tf
    tf.random.set_seed(int(seed))
    np.random.seed(int(seed))
    min_len = int(min_len)
    # images go to a disk-backed memmap (uint8), so thousands of examples fit a small memory budget
    mm_path = out_npz + ".images.u8"
    n, Y, cap = 0, [], 256
    X = np.lib.format.open_memmap(mm_path + ".npy", mode="w+", dtype=np.uint8, shape=(cap, *SHAPE))
    for src in examples.split(","):
        for rec in tf.data.TFRecordDataset([src], compression_type="GZIP"):
            ex = tf.train.Example()
            ex.ParseFromString(rec.numpy())
            v = _variant(ex)
            if not any(abs(len(a) - len(v.reference_bases)) >= min_len for a in v.alternate_bases):
                continue
            f = ex.features.feature
            if n == cap:
                X.flush()
                del X
                cap *= 2
                old = np.load(mm_path + ".npy", mmap_mode="r")
                X2 = np.lib.format.open_memmap(mm_path + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(cap, *SHAPE))
                X2[:n] = old[:n]
                X2.flush()
                del old, X2
                os.replace(mm_path + ".tmp.npy", mm_path + ".npy")
                X = np.load(mm_path + ".npy", mmap_mode="r+")
            X[n] = np.frombuffer(f["image/encoded"].bytes_list.value[0], np.uint8).reshape(SHAPE)
            Y.append(int(f["label"].int64_list.value[0]))
            n += 1
    if not n:
        raise SystemExit("no SV-sized labeled examples")
    X.flush()
    Y = np.array(Y)
    print(json.dumps({"examples": int(n), "labels": np.bincount(Y, minlength=3).tolist()}), flush=True)
    m = _model()
    _load_npz(m, init_npz)
    names = [layer.name for layer in m.layers]
    start = names.index(train_from) + 1 if train_from in names else 0
    for i, layer in enumerate(m.layers):
        layer.trainable = i >= start and not isinstance(layer, tf.keras.layers.BatchNormalization)
    print(json.dumps({"train_from": train_from, "trainable_params": int(sum(int(tf.size(w)) for w in m.trainable_weights))}), flush=True)
    opt = tf.keras.optimizers.SGD(learning_rate=float(lr), momentum=0.9)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()

    @tf.function
    def step(x, y):
        with tf.GradientTape() as t:
            p = m((tf.cast(x, tf.float32) - 128.0) / 128.0, training=False)
            loss = loss_fn(y, p)
        g = t.gradient(loss, m.trainable_weights)
        opt.apply_gradients(zip(g, m.trainable_weights))
        return loss

    rng = np.random.default_rng(int(seed))
    b = int(batch)
    for i in range(int(steps)):
        idx = np.sort(rng.integers(0, len(Y), b))
        loss = step(np.asarray(X[idx]), tf.one_hot(Y[idx], 3))
        if i % 20 == 0 or i == int(steps) - 1:
            print(json.dumps({"step": i, "loss": round(float(loss), 4)}), flush=True)
    p = np.concatenate([m((np.asarray(X[i:min(i + 32, len(Y))]).astype(np.float32) - 128) / 128,
                          training=False).numpy() for i in range(0, len(Y), 32)])
    print(json.dumps({"train_acc": round(float((p.argmax(1) == Y).mean()), 4)}), flush=True)
    _save_npz(m, out_npz)
    del X
    os.remove(mm_path + ".npy")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"export-base": export_base, "npz2ckpt": npz2ckpt, "filter": filter_examples,
     "finetune": finetune}[cmd](*args)
