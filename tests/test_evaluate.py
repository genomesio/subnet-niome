from types import SimpleNamespace

import numpy as np

from niome.config import Config
from niome.validator import evaluate as evaluation
from niome.validator.king import Entry


def test_experimental_finetune_keeps_submitted_model_hash(monkeypatch, tmp_path):
    class Regions:
        def chroms(self):
            return ["chr1"]

        def overlaps(self, chrom, start, end):
            return True

    monkeypatch.setattr(evaluation.Intervals, "read_bed", staticmethod(lambda _: Regions()))
    monkeypatch.setattr(evaluation, "EXPERIMENTAL_FINETUNE_HOTKEY", "target-hotkey")
    monkeypatch.setattr(evaluation.B, "load_npz_weights", lambda path: {"weight": np.array([1.0])})
    monkeypatch.setattr(evaluation.B, "canonical_digest", lambda weights: "fine-tuned-tensor-digest")
    monkeypatch.setattr(evaluation, "evaluate", lambda *args: SimpleNamespace(
        valid=True, counts=np.ones((1, 1, 6)), n_calls=1))
    monkeypatch.setattr(evaluation, "output_fingerprint", lambda *args: "calls-hash")

    class Runtime:
        def __init__(self):
            self.prepared = []
            self.installed = None

        def stage_reference(self, reference):
            pass

        def prepare_task(self, task_dir, name, **kwargs):
            self.prepared.append((name, kwargs))
            return "training-task" if kwargs.get("truth") else "calling-task"

        def finetune(self, example_rels, init_npz, out_npz, **kwargs):
            assert example_rels == ["training-task"]
            assert init_npz == "submitted.npz"
            with open(out_npz, "wb") as fh:
                fh.write(b"fine-tuned weights")

        def install_weights(self, npz_path, key, log=None):
            self.installed = npz_path
            return "model"

        def call(self, task_rel, model_rel, out, log=None):
            assert task_rel == "calling-task"
            assert model_rel == "model"

        def remove_model(self, key):
            pass

    runtime = Runtime()
    submitted_hash = "a" * 64
    entry = Entry("target-hotkey", 1, submitted_hash, 100, npz_path="submitted.npz",
                  digest="submitted-tensor-digest", valid=True, status="ok")
    run_dir = tmp_path / "runs"

    evaluation.score_entries(
        [entry], str(tmp_path), str(run_dir), Config(), runtime, "epoch_1",
        labeler=object(), log=lambda *args, **kwargs: None)

    assert runtime.prepared[1][1]["truth"].endswith("private/truth.vcf.gz")
    assert runtime.installed == entry.npz_path
    assert entry.model_hash == submitted_hash
    assert entry.digest == "fine-tuned-tensor-digest"
    assert entry.npz_path.endswith(".finetuned.npz")
    assert entry.valid
