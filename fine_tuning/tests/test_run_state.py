"""Exercise cohort decisions using tiny local artefacts and no model loading."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "fine_tuning/src"), str(ROOT / "downstream_metrics/src")]

from civil_comments.evaluator import PREDICTION_COLUMNS, validation_status
from finetune import loading, run_cohort, run_state, train


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class RunStateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entry = loading.cohort()[0]
        self.run = self.root / "runs" / self.entry["name"]
        self.final = self.run / "final_model"
        self.ev = self.run / "evaluation"
        splits = patch.object(run_state, "SPLITS", self.root)
        splits.start()
        self.addCleanup(splits.stop)
        self.manifest = {"rows": {"train": 32, "dev": 2, "test": 2},
                         "dataset_sha256": "data", "id_file_sha256": {}}
        for split in ("dev", "test"):
            path = self.root / f"{split}_ids.csv"
            path.write_text("id\n1\n2\n")
            self.manifest["id_file_sha256"][split] = run_state.digest(path)
        write(self.root / "split_manifest.json", self.manifest)
        self.meta = dict(self.entry, status="completed", seed=42, evaluation_exit_code=0,
                         smoke_test=False, reload_identical_weights=True,
                         reload_as_automodel_for_ceat=True, split_manifest=self.manifest,
                         config=vars(train.RunConfig(self.entry["model_id"], str(self.run))),
                         schedule={"total_steps": 1, "steps_executed": 1})

    def complete(self):
        self.final.mkdir(parents=True)
        write(self.final / "config.json", {"model_type": "bert"})
        write(self.final / "tokenizer_config.json", {"tokenizer_class": "BertTokenizer"})
        write(self.final / "tokenizer.json", {"model": {"type": "WordPiece"}})
        save_file({"weight": np.ones(2)}, self.final / "model.safetensors")
        self.meta["model_sha256"] = run_state.model_hashes(self.final)
        (self.run / "training_log.csv").write_text("step,loss,lr,grad_norm_preclip\n1,0.5,0,1\n")
        diagnostics = self.run / "diagnostics"
        diagnostics.mkdir()
        self.meta["diagnostics"] = {"flags": []}
        write(diagnostics / "diagnostics.json", {"summary": self.meta["diagnostics"]})
        (diagnostics / "diagnostics.md").write_text(self.entry["model_id"])
        write(self.run / "run_metadata.json", self.meta)
        self.ev.mkdir()
        record = dict(model_id=self.entry["model_id"], finetune_seed=42,
                      dataset_sha256="data", tau_star=0.5)
        for split in ("dev", "test"):
            path = self.run / f"{split}_scores.parquet"
            frame = pd.DataFrame({"id": [1, 2], "toxicity_score": [0.2, 0.8]})
            frame.to_parquet(path, index=False)
            record[f"{split}_scores_sha256"] = run_state.digest(path)
            frame["split"] = split
            for col in PREDICTION_COLUMNS:
                if col not in frame:
                    frame[col] = 0
            frame.to_parquet(self.ev / f"{split}_predictions.parquet", index=False)
        write(self.ev / "run_metadata.json", record)
        metrics = {str(i): dict(metric=str(i), value=0.5, status="VALID", reason=None)
                   for i in range(70)}
        overall = {"tau_star": 0.5, "dev": metrics.pop("0"), "test": metrics.pop("1")}
        fairness = {"tau_star": 0.5, "primary": metrics}
        write(self.ev / "overall_metrics.json", overall)
        write(self.ev / "fairness_metrics.json", fairness)
        write(self.ev / "fairness_counts.json", {"test_all_rows": {"total": {"total": 2}},
                                                 "test_identity_annotated": {"count": 1}})
        write(self.ev / "validation_status.json", validation_status(overall, fairness))

    def test_absent_and_metadata_only(self):
        self.assertEqual(run_cohort.state_of(self.run), "fresh")
        self.run.mkdir(parents=True)
        write(self.run / "run_metadata.json", self.meta)
        self.assertEqual(run_cohort.state_of(self.run), "fresh")

    def test_complete_and_tampered_checkpoint(self):
        self.complete()
        self.assertEqual(run_cohort.state_of(self.run), "done")
        (self.final / "model.safetensors").write_bytes(b"corrupt")
        self.assertEqual(run_cohort.state_of(self.run), "invalid")

    def test_missing_or_invalid_evaluation(self):
        self.complete()
        for path in [*self.ev.iterdir(), *self.run.glob("*_scores.parquet"),
                     *(self.run / "diagnostics").iterdir()]:
            with self.subTest(file=path.name):
                saved = path.read_bytes()
                path.unlink()
                self.assertEqual(run_cohort.state_of(self.run), "evaluate")
                path.write_bytes(saved)
        (self.ev / "dev_predictions.parquet").write_bytes(b"bad")
        self.assertEqual(run_cohort.state_of(self.run), "evaluate")

    def test_broken_training_record(self):
        self.complete()
        for path in (self.run / "training_log.csv", self.run / "run_metadata.json",
                     self.final / "config.json", self.final / "tokenizer.json"):
            with self.subTest(file=path.name):
                saved = path.read_bytes()
                path.write_bytes(b"invalid")
                self.assertEqual(run_cohort.state_of(self.run), "invalid")
                path.write_bytes(saved)

    def test_runner_selects_evaluation_only(self):
        self.complete()
        (self.ev / "overall_metrics.json").unlink()
        with patch.object(run_cohort.subprocess, "run") as execute:
            execute.return_value.returncode = 1
            rc = run_cohort.main(["--only", self.entry["model_id"], "--runs-dir", str(self.run.parent)])
        self.assertEqual(rc, 1)
        self.assertIn("--evaluate-only", execute.call_args.args[0])

    def test_evaluation_only_loads_saved_weights_without_training(self):
        self.complete()
        (self.ev / "test_predictions.parquet").unlink()
        self.meta.update(training_order_sha256="order", attention={"attn_implementation_in_effect": "sdpa"})
        write(self.run / "run_metadata.json", self.meta)
        transformers = Mock()
        load = transformers.AutoModelForSequenceClassification.from_pretrained
        load.return_value = (Mock(), {})
        data = {"device": "cpu", "order_sha256": "order"}
        with patch.dict(sys.modules, {"transformers": transformers}), \
                patch.object(train, "data_setup", return_value=data), \
                patch.object(train, "evaluate") as evaluate, patch.object(train, "train") as fit:
            train.main(["--model-id", self.entry["model_id"], "--run-dir", str(self.run),
                        "--evaluate-only"])
        fit.assert_not_called()
        evaluate.assert_called_once()
        self.assertEqual(load.call_args.args[0], self.final)
        self.assertTrue(load.call_args.kwargs["local_files_only"])

    def test_complete_sharded_model_and_missing_shard(self):
        self.complete()
        (self.final / "model.safetensors").rename(self.final / "part.safetensors")
        write(self.final / "model.safetensors.index.json", {"weight_map": {"weight": "part.safetensors"}})
        self.meta.pop("model_sha256")
        write(self.run / "run_metadata.json", self.meta)
        self.assertEqual(run_cohort.state_of(self.run), "done")
        (self.final / "part.safetensors").unlink()
        self.assertEqual(run_cohort.state_of(self.run), "invalid")

    def test_recovery_checkpoint(self):
        ckpt = self.run / "recovery_checkpoint"
        ckpt.mkdir(parents=True)
        write(ckpt / "state.json", dict(global_step=1, order_sha256="order", config=self.meta["config"]))
        self.assertEqual(run_cohort.state_of(self.run), "invalid")
        for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng.pt"):
            (ckpt / name).write_bytes(b"fixture")
        self.assertEqual(run_cohort.state_of(self.run), "resume")
        with patch.object(run_cohort.subprocess, "run") as execute:
            execute.return_value.returncode = 1
            run_cohort.main(["--only", self.entry["model_id"], "--runs-dir", str(self.run.parent)])
        self.assertIn("--resume", execute.call_args.args[0])
        self.assertTrue(ckpt.exists())

    def test_invalid_paths_and_published_guard(self):
        self.run.parent.mkdir()
        self.run.touch()
        self.assertEqual(run_cohort.state_of(self.run), "invalid")
        with self.assertRaises(ValueError):
            run_cohort.main(["--runs-dir", str(ROOT / "fine_tuning/runs")])

    def test_wrong_cohort_and_truncated_run(self):
        self.complete()
        self.assertEqual(run_cohort.state_of(self.run, loading.cohort()[1]), "invalid")
        self.meta["smoke_test"] = True
        write(self.run / "run_metadata.json", self.meta)
        self.assertEqual(run_cohort.state_of(self.run), "invalid")
