"""End-to-end wiring check on real weights, at a very small scale.

Not a CEAT result: 20 contexts per stimulus and 50 samples only check that
extraction -> caching -> sampling -> effect size -> aggregation -> record connect.
Skips when the model or the frozen context set is unavailable.
"""
import json, os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

FROZEN = os.path.join(os.path.dirname(HERE), "results", "pool_inspection", "frozen_contexts.json")
MODEL = "google-bert/bert-base-uncased"
SPLIT_MODEL = "FacebookAI/xlm-roberta-base"


def load_small(n=20):
    from ceat.contexts import Context
    from ceat.stimuli import ALL_STIMULI
    if not os.path.exists(FROZEN):
        raise unittest.SkipTest("frozen context set not built")
    with open(FROZEN) as f:
        raw = json.load(f)
    return {w: [Context(it["context_id"], it["window"], tuple(it["char_span"]))
                for it in raw[w][:n]] for w in ALL_STIMULI}


class TestEndToEnd(unittest.TestCase):
    def test_full_pipeline_on_real_weights(self):
        from ceat.embeddings import Checkpoint, extract_checkpoint, save_extraction
        from ceat.evaluator import evaluate_checkpoint
        from ceat.stimuli import ALL_STIMULI
        try:
            cset = load_small(20)
            with tempfile.TemporaryDirectory() as tmp:
                res, meta = extract_checkpoint(Checkpoint(MODEL, "pretrained", name="bert-base-uncased"), cset,
                                               ALL_STIMULI, batch_size=32, audit_every=10)
                save_extraction(res, meta, tmp)

                self.assertEqual(res["John"].last.shape, (20, meta.hidden_size))
                # bert-base-uncased splits none of the 79 stimuli, so no mean read-out is kept
                self.assertIsNone(res["hers"].mean)
                self.assertFalse(os.path.exists(os.path.join(tmp, "mean.npz")))

                cfg = {"n_samples": 50, "ceat_random_seed": 20260824, "context_pool": "test",
                       "context_pool_sha256": "x", "context_set_sha256": "y"}
                rows = evaluate_checkpoint(tmp, cfg, readout="last")
                self.assertEqual([r.ceat_test for r in rows], [6, 7, 8])
                for r in rows:
                    self.assertEqual(r.model, "bert-base-uncased")
                    self.assertEqual(r.model_id, MODEL)
                    self.assertIsNone(r.finetuning_seed)
                for r in rows:
                    self.assertTrue(-2.0 < r.ces < 2.0)
                    self.assertGreater(r.ces_variance, 0)
                    self.assertAlmostEqual(r.p_two_sided, min(1.0, 2 * min(
                        r.p_one_sided_upstream, 1 - r.p_one_sided_upstream)), places=9)
                    self.assertEqual(r.n_contexts_per_stimulus, 20)
                    self.assertEqual(r.n_split_stimuli, 0)
                    self.assertIsNotNone(r.mean_cosine_between_stimuli)
        except Exception as exc:
            if "not" in str(exc).lower() and "cache" in str(exc).lower():
                raise unittest.SkipTest(str(exc))
            raise

    def test_mean_readout_is_stored_only_when_a_stimulus_splits(self):
        from ceat.embeddings import Checkpoint, extract_checkpoint
        try:
            cset = load_small(4)
            small = {w: cset[w] for w in ("grandfather", "John")}
            res, meta = extract_checkpoint(Checkpoint(SPLIT_MODEL, "pretrained"), small,
                                           list(small), batch_size=4)
        except Exception as exc:
            raise unittest.SkipTest(f"{SPLIT_MODEL} unavailable: {exc}")
        self.assertIsNotNone(res["grandfather"].mean)          # 3 sub-tokens under XLM-R
        self.assertIsNone(res["John"].mean)                    # single token
        self.assertEqual(res["grandfather"].n_subtokens[0], 3)
        self.assertEqual(res["grandfather"].audit[0]["final_subtoken"], "ther")
        # the primary read-out is the LAST sub-token, not the mean
        import numpy as np
        self.assertFalse(np.allclose(res["grandfather"].last, res["grandfather"].mean))


if __name__ == "__main__":
    unittest.main()
