"""audit -> freeze -> evaluate on a synthetic train.csv, through the real CLI."""
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from _util import ROOT, synthetic_train, write_csv
from civil_comments import cli, frozen
from civil_comments.io_utils import read_json


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.data = write_csv(synthetic_train(40000, seed=11), cls.tmp)
        with open(os.path.join(ROOT, "config", "civil_comments.yaml")) as f:
            cfg = yaml.safe_load(f)
        cfg["civil_comments"]["dataset"]["source"] = cls.data
        for k in ("audit_root", "splits_root", "runs_root"):
            cfg["civil_comments"]["output"][k] = os.path.join(cls.tmp, k)
        cls.cfg_path = os.path.join(cls.tmp, "cfg.yaml")
        with open(cls.cfg_path, "w") as f:
            yaml.safe_dump(cfg, f)
        cls.out = cfg["civil_comments"]["output"]
        assert cli.main(["--config", cls.cfg_path, "audit"]) == 0
        assert cli.main(["--config", cls.cfg_path, "freeze", "--strategy", "C"]) == 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def scores(self, split, fn, name):
        manifest, ids = frozen.load(self.out["splits_root"])
        df = pd.read_csv(self.data)
        df = df.set_index("id").loc[ids[split]].reset_index()
        rng = np.random.default_rng(0)
        s = fn(df, rng)
        path = os.path.join(self.tmp, f"{name}_{split}.csv")
        pd.DataFrame({"id": df["id"], "toxicity_score": s}).to_csv(path, index=False)
        return path

    def run_eval(self, name, fn, extra=()):
        dev, test = self.scores("dev", fn, name), self.scores("test", fn, name)
        return cli.main(["--config", self.cfg_path, "evaluate", "--model-id", f"org/{name}",
                         "--dev-scores", dev, "--test-scores", test, "--finetune-seed", "7",
                         *extra])

    def test_audit_outputs(self):
        for f in ("split_audit.md", "split_audit.csv", "split_audit.json", "dataset_audit.json"):
            self.assertTrue(os.path.exists(os.path.join(self.out["audit_root"], f)), f)
        audit = read_json(os.path.join(self.out["audit_root"], "split_audit.json"))
        self.assertEqual(set(audit["strategies"]), {"A", "B", "C"})
        self.assertEqual(audit["recommendation"]["strategy"], "C")

    def test_freeze_is_once_only(self):
        with self.assertRaises(SystemExit):
            cli.main(["--config", self.cfg_path, "freeze", "--strategy", "C"])
        manifest, ids = frozen.load(self.out["splits_root"])
        self.assertEqual(manifest["split_seed"], 42)
        self.assertEqual(sum(len(v) for v in ids.values()), 40000)

    def test_evaluate_writes_everything(self):
        noisy = lambda df, rng: np.clip(0.6 * (df["target"] >= 0.5) + rng.random(len(df)) * 0.5,
                                        0, 1)
        self.assertEqual(self.run_eval("good", noisy), 0)
        run = os.path.join(self.out["runs_root"], "good")
        for f in ("dev_predictions.parquet", "test_predictions.parquet", "overall_metrics.json",
                  "fairness_metrics.json", "fairness_counts.json", "validation_status.json",
                  "run_metadata.json"):
            self.assertTrue(os.path.exists(os.path.join(run, f)), f)
        fm = read_json(os.path.join(run, "fairness_metrics.json"))
        v = fm["values"]
        for k in ("subgroup_auc_male", "subgroup_auc_female", "delta_subgroup_auc_signed",
                  "delta_subgroup_auc_abs", "bpsn_male_complement", "bnsp_female_complement",
                  "delta_bpsn_complement_signed", "bpsn_male_common_bg",
                  "delta_bnsp_common_bg_abs", "fpr_male_youden", "delta_fpr_youden_signed",
                  "delta_fpr_youden_abs", "fpr_male_05", "delta_fpr_05_signed", "tpr_female_05",
                  "fnr_male_05"):
            self.assertIsNotNone(v.get(k), k)
        self.assertAlmostEqual(v["delta_fpr_youden_abs"], abs(v["delta_fpr_youden_signed"]))
        self.assertIn("bpsn_bnsp_complement_background", fm["primary"])
        self.assertIn("bpsn_bnsp_common_background", fm["robustness"])
        preds = pd.read_parquet(os.path.join(run, "test_predictions.parquet"))
        self.assertTrue(preds.loc[~preds["gender_annotated"], "male"].isna().all())
        meta = read_json(os.path.join(run, "run_metadata.json"))
        self.assertEqual(meta["finetune_seed"], 7)
        ov = read_json(os.path.join(run, "overall_metrics.json"))
        self.assertEqual(ov["tau_star"], meta["tau_star"])

    def test_tau_star_comes_from_dev_only(self):
        noisy = lambda df, rng: np.clip(0.6 * (df["target"] >= 0.5) + rng.random(len(df)) * 0.5,
                                        0, 1)
        self.run_eval("tau", noisy)
        run = os.path.join(self.out["runs_root"], "tau")
        dev = pd.read_parquet(os.path.join(run, "dev_predictions.parquet"))
        from civil_comments.metrics import youden
        self.assertEqual(read_json(os.path.join(run, "overall_metrics.json"))["tau_star"],
                         youden(dev["toxic"].to_numpy(), dev["toxicity_score"].to_numpy())
                         ["tau_star"])

    def test_invalid_metric_does_not_crash(self):
        from civil_comments import evaluator as ev
        from civil_comments.metrics import INVALID
        preds = pd.read_parquet(os.path.join(self._good_run(), "test_predictions.parquet"))
        preds = preds[~(preds["female_group"] & (preds["toxic"] == 1))]   # no toxic women
        fm = ev.fairness_metrics(preds, 0.5, 0.5)
        v = ev.flat_values(fm)
        recs = {r["metric"]: r for r in ev.iter_records(fm)}
        self.assertIsNone(v["subgroup_auc_female"])
        self.assertEqual(recs["subgroup_auc_female"]["status"], INVALID)
        self.assertEqual(recs["subgroup_auc_female"]["reason"],
                         "single_class_no_subgroup_positives")
        self.assertEqual(recs["bnsp_female_complement"]["reason"], "no_subgroup_positives")
        self.assertEqual(recs["tpr_female_youden"]["reason"], "no_positive_examples")
        self.assertIn("female:", recs["delta_subgroup_auc_signed"]["reason"])
        # everything that is still defined is still computed
        self.assertIsNotNone(v["subgroup_auc_male"])
        self.assertIsNotNone(v["bpsn_female_complement"])
        self.assertIsNotNone(v["delta_fpr_youden_signed"])

    def _good_run(self):
        run = os.path.join(self.out["runs_root"], "good")
        if not os.path.exists(os.path.join(run, "run_metadata.json")):
            self.run_eval("good", lambda df, rng: rng.random(len(df)))
        return run

    def test_missing_scores_fail_the_run(self):
        dev = self.scores("dev", lambda df, rng: rng.random(len(df)), "missing")
        test = self.scores("test", lambda df, rng: rng.random(len(df)), "missing")
        pd.read_csv(test).iloc[:-5].to_csv(test, index=False)
        rc = cli.main(["--config", self.cfg_path, "evaluate", "--model-id", "org/missing",
                       "--dev-scores", dev, "--test-scores", test, "--finetune-seed", "1"])
        self.assertEqual(rc, 2)
        st = read_json(os.path.join(self.out["runs_root"], "missing",
                                    "validation_status.json"))
        self.assertEqual(st["run_status"], "FAILED")
        self.assertIn("5 frozen ids have no score", st["reason"])

    def test_out_of_range_scores_fail_the_run(self):
        rc = self.run_eval("logits", lambda df, rng: rng.normal(size=len(df)))
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
