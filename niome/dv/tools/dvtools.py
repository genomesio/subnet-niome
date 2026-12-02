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


def _sv_sized(v, min_len):
    """SV-sized site: some ALT changes the length by >= min_len, or replaces >= min_len reference bases
    with a same-length sequence (an explicit inversion)."""
    r = len(v.reference_bases)
    return any(abs(len(a) - r) >= min_len or (len(a) == r >= min_len) for a in v.alternate_bases)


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
            if _sv_sized(v, min_len):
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


def _load_labeled(examples, min_len, mm_path):
    """SV-sized labeled examples from comma-separated tfrecord.gz files -> (uint8 memmap X, labels Y).
    Images go to a disk-backed memmap, so thousands of examples fit a small memory budget."""
    import numpy as np
    import tensorflow as tf
    n, Y, cap = 0, [], 256
    X = np.lib.format.open_memmap(mm_path + ".npy", mode="w+", dtype=np.uint8, shape=(cap, *SHAPE))
    for src in [s for s in examples.split(",") if s]:
        for rec in tf.data.TFRecordDataset([src], compression_type="GZIP"):
            ex = tf.train.Example()
            ex.ParseFromString(rec.numpy())
            v = _variant(ex)
            if not _sv_sized(v, min_len):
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
    X.flush()
    return X[:n], np.array(Y, dtype=np.int64)


def finetune(examples, init_npz, out_npz, steps="200", lr="1e-4", batch="8", min_len="30", seed="0",
             train_from="mixed9", val_examples="", save_every="0"):
    """Fine-tune DeepVariant on labeled examples (make_examples --mode training), keeping only
    SV-sized candidates (|len(REF)-len(ALT)| >= min_len). ``examples`` / ``val_examples`` are
    comma-separated lists of tfrecord.gz files; the validation set is never trained on and is what the
    reported loss/accuracy should be judged by (training-set accuracy only measures memorisation).
    SGD+momentum, small batches; layers up to ``train_from`` (an InceptionV3 block name, e.g. mixed9)
    stay frozen, BatchNorm statistics are never updated. Every weight -- trained or not -- is written
    out, so the result is always a full DeepVariant checkpoint."""
    import numpy as np
    import tensorflow as tf
    tf.random.set_seed(int(seed))
    np.random.seed(int(seed))
    min_len = int(min_len)
    X, Y = _load_labeled(examples, min_len, out_npz + ".images.u8")
    if not len(Y):
        raise SystemExit("no SV-sized labeled examples")
    Xv, Yv = _load_labeled(val_examples, min_len, out_npz + ".val.u8")
    print(json.dumps({"examples": int(len(Y)), "labels": np.bincount(Y, minlength=3).tolist(),
                      "val_examples": int(len(Yv)), "val_labels": np.bincount(Yv, minlength=3).tolist(),
                      "epochs": round(int(steps) * int(batch) / len(Y), 1)}), flush=True)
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

    def evaluate(Xs, Ys):
        p = np.concatenate([m((np.asarray(Xs[i:i + 32]).astype(np.float32) - 128) / 128, training=False).numpy()
                            for i in range(0, len(Ys), 32)])
        loss = float(loss_fn(tf.one_hot(Ys, 3), p))
        acc = (p.argmax(1) == Ys)
        per_class = [round(float(acc[Ys == k].mean()), 4) if (Ys == k).any() else None for k in range(3)]
        return {"loss": round(loss, 4), "acc": round(float(acc.mean()), 4), "acc_by_label": per_class}

    tr_idx = np.sort(np.random.default_rng(int(seed) + 1).permutation(len(Y))[:512])  # fixed train probe

    def train_probe():
        return evaluate(X[tr_idx], Y[tr_idx])

    first = {"step": -1, "train": train_probe()}
    if len(Yv):
        first["val"] = evaluate(Xv, Yv)
    print(json.dumps(first), flush=True)
    rng = np.random.default_rng(int(seed))
    b = int(batch)
    every = max(1, int(steps) // 10)
    save_every = int(save_every)   # >0: also write out_npz with .step<N>.npz checkpoints
    for i in range(int(steps)):
        idx = np.sort(rng.integers(0, len(Y), b))
        loss = step(np.asarray(X[idx]), tf.one_hot(Y[idx], 3))
        if i % every == 0 or i == int(steps) - 1:
            row = {"step": i, "batch_loss": round(float(loss), 4), "train": train_probe()}
            if len(Yv):
                row["val"] = evaluate(Xv, Yv)
            print(json.dumps(row), flush=True)
        if save_every and (i + 1) % save_every == 0 and i + 1 < int(steps):
            _save_npz(m, out_npz[:-4] + f".step{i + 1}.npz")
            print(json.dumps({"checkpoint": i + 1}), flush=True)
    final = {"train": evaluate(X, Y)}
    if len(Yv):
        final["val"] = evaluate(Xv, Yv)
    print(json.dumps(final), flush=True)
    _save_npz(m, out_npz)
    del X, Xv
    for path in (out_npz + ".images.u8.npy", out_npz + ".val.u8.npy"):
        if os.path.exists(path):
            os.remove(path)


def cvo2vcf(cvo, fai, out_vcf, qual_filter="1.0"):
    """Protocol v4 postprocess: one VCF record per call_variants output, genotype = argmax of the
    model's probabilities. Unlike postprocess_variants it never overrides the model: no AD=0
    uncall (DeepVariant assigns no reads to some imported SV alleles, e.g. long insertions, and
    would force ./. whatever the weights say) and no overlap resolution (candidates are biallelic,
    one per start). QUAL = -10 log10 P(0/0); FILTER RefCall (0/0) / LowQual (QUAL < qual_filter) /
    PASS, as in DeepVariant. Writes plain VCF sorted in .fai contig order."""
    import math
    import tensorflow as tf
    from deepvariant.protos import deepvariant_pb2
    contigs = [line.split("\t")[:2] for line in open(fai) if line.strip()]
    order = {c: i for i, (c, _) in enumerate(contigs)}
    rows = []
    for rec in tf.data.TFRecordDataset(cvo.split(","), compression_type="GZIP"):
        o = deepvariant_pb2.CallVariantsOutput()
        o.ParseFromString(rec.numpy())
        v, p = o.variant, list(o.genotype_probabilities)
        if len(v.alternate_bases) != 1 or len(p) != 3:
            continue                              # v4 candidates are biallelic
        k = max(range(3), key=lambda i: p[i])
        gt = ("0/0", "0/1", "1/1")[k]
        q = min(99.0, -10 * math.log10(max(p[0], 1e-10)))
        gq = int(min(99, round(-10 * math.log10(max(1 - p[k], 1e-10)))))
        flt = "RefCall" if k == 0 else ("LowQual" if q < float(qual_filter) else "PASS")
        rows.append((order[v.reference_name], v.start, v.reference_name, v.reference_bases,
                     v.alternate_bases[0], f"{q:.1f}", flt, v.end, gt, gq))
    rows.sort(key=lambda r: (r[0], r[1], r[4]))
    with open(out_vcf, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write('##FILTER=<ID=PASS,Description="All filters passed">\n')
        fh.write('##FILTER=<ID=RefCall,Description="Genotyping model thinks this site is reference">\n')
        fh.write('##FILTER=<ID=LowQual,Description="Confidence in this variant being real is below calling threshold">\n')
        fh.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position (0-based exclusive)">\n')
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write('##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Conditional genotype quality">\n')
        for c, n in contigs:
            fh.write(f"##contig=<ID={c},length={n}>\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for _, s, c, ref, alt, q, flt, e, gt, gq in rows:
            fh.write(f"{c}\t{s + 1}\t.\t{ref}\t{alt}\t{q}\t{flt}\tEND={e}\tGT:GQ\t{gt}:{gq}\n")
    print(json.dumps({"cvo2vcf": len(rows)}))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"export-base": export_base, "npz2ckpt": npz2ckpt, "filter": filter_examples,
     "finetune": finetune, "cvo2vcf": cvo2vcf}[cmd](*args)
