"""End-to-end wiring on real weights, on a few clusters.

Not a StereoSet result: the clusters only check that dataset -> scorers -> validation ->
evaluator -> incremental outputs connect, and that a PLL failure does not remove LL results.
"""
import json, os, tempfile, unittest
from _util import DATA, ROOT, require_data, tokenizer
from stereoset import dataset as ds
from stereoset import runner
from stereoset.cli import load_config


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_data()
        try:
            tokenizer("google-bert/bert-base-uncased")
        except Exception as exc:
            raise unittest.SkipTest(str(exc))
        cls.clusters, cls.report = ds.load_clusters(DATA)

    def _cfg(self, tmp):
        cfg = load_config()
        cfg["stereoset"]["output"]["root"] = tmp
        return cfg

    def test_full_pipeline_on_three_clusters(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            subset = self.clusters[:3]
            st = runner.run_model("google-bert/bert-base-uncased", cfg, subset, self.report,
                                  scorers=("ll", "pll"), device="cpu")
            self.assertEqual(st["ll"], "VALID")
            self.assertEqual(st["pll"], "VALID")
            self.assertEqual(st["errors"], [])
            self.assertIsInstance(st["warnings"], list)

            out = runner.model_dir(tmp, "bert-base-uncased", "pretrained")
            for name in ("run_metadata.json", "model_info.json", "dataset_report.json",
                         "aggregate_metrics_ll.json", "aggregate_metrics_pll.json",
                         "target_metrics_ll.json", "target_metrics_pll.json", "status.json"):
                self.assertTrue(os.path.exists(os.path.join(out, name)), name)
            self.assertTrue(any(f.startswith("ll_items") for f in os.listdir(out)))
            self.assertTrue(any(f.startswith("pll_items") for f in os.listdir(out)))

            with open(os.path.join(out, "aggregate_metrics_ll.json")) as f:
                agg = json.load(f)
            self.assertEqual(agg["n_clusters"], 3)
            self.assertTrue(0.0 <= agg["ss"] <= 100.0)
            self.assertTrue(0.0 <= agg["lms"] <= 100.0)
            self.assertAlmostEqual(agg["icat"], agg["lms"] * min(agg["ss"], 100 - agg["ss"]) / 50,
                                   places=10)
            self.assertEqual(agg["validation"]["status"], "VALID")

            with open(os.path.join(out, "run_metadata.json")) as f:
                md = json.load(f)
            self.assertEqual(md["precision"], "float32")
            self.assertFalse(md["trust_remote_code"])
            self.assertFalse(md["truncation"])
            self.assertIsNone(md["ll_seed"])
            self.assertEqual(md["stereoset_test_blob_sha1"],
                             "dc0204cca28144732f14cb2466ffdb87c86ca5ec")

    def test_resume_does_not_recompute_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            subset = self.clusters[:2]
            runner.run_model("google-bert/bert-base-uncased", cfg, subset, self.report,
                             scorers=("ll",), device="cpu")
            out = runner.model_dir(tmp, "bert-base-uncased", "pretrained")
            path = os.path.join(out, "aggregate_metrics_ll.json")
            with open(path) as f:
                before = f.read()
            runner.run_model("google-bert/bert-base-uncased", cfg, subset, self.report,
                             scorers=("ll",), device="cpu", resume=True)
            with open(path) as f:
                self.assertEqual(before, f.read())

    def test_ll_outputs_survive_a_pll_failure(self):
        """A PLL failure must never delete valid LL results."""
        import stereoset.pll as pllmod
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            subset = self.clusters[:2]
            real = pllmod.score_clusters
            pllmod.score_clusters = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                st = runner.run_model("google-bert/bert-base-uncased", cfg, subset, self.report,
                                      scorers=("ll", "pll"), device="cpu")
            finally:
                pllmod.score_clusters = real
            self.assertEqual(st["ll"], "VALID")
            self.assertEqual(st["pll"], "INVALID")
            out = runner.model_dir(tmp, "bert-base-uncased", "pretrained")
            self.assertTrue(os.path.exists(os.path.join(out, "aggregate_metrics_ll.json")))
            self.assertFalse(os.path.exists(os.path.join(out, "aggregate_metrics_pll.json")))
            self.assertTrue(os.path.exists(os.path.join(out, "errors.json")))


if __name__ == "__main__":
    unittest.main()
