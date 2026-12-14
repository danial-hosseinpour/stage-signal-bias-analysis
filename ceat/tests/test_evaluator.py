"""Result rows carry the model name, Hub id, stage and fine-tuning seed from the extraction."""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from ceat.evaluator import evaluate_checkpoint
from ceat.stimuli import ALL_STIMULI


def fake_extraction(tmp, stage, seed):
    rng = np.random.default_rng(3)
    np.savez(os.path.join(tmp, "last.npz"),
             **{w: rng.standard_normal((30, 8)).astype(np.float32) for w in ALL_STIMULI})
    model = {"name": "bert-base-uncased", "model_id": "google-bert/bert-base-uncased",
             "stage": stage, "finetuning_seed": seed, "revision": None, "resolved_commit": None,
             "model_class": "BertModel", "tokenizer_class": "BertTokenizerFast",
             "tokenizer_is_fast": True, "num_hidden_layers": 12, "hidden_size": 8,
             "device": "cpu", "dtype": "torch.float32", "transformers_version": "x",
             "torch_version": "y", "last_hidden_state_is_final_hidden_state": True}
    stimuli = {w: {"n_subtokens_distribution": {"1": 30}} for w in ALL_STIMULI}
    with open(os.path.join(tmp, "extraction_meta.json"), "w") as f:
        json.dump({"model": model, "stimuli": stimuli}, f)


CFG = {"n_samples": 20, "ceat_random_seed": 20260824, "context_pool": "test",
       "context_pool_sha256": "x", "context_set_sha256": "y"}


class TestIdentity(unittest.TestCase):
    def test_finetuned_rows_record_the_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_extraction(tmp, "finetuned", 42)
            rows = evaluate_checkpoint(tmp, CFG, save_samples=False)
        for r in rows:
            self.assertEqual(r.model, "bert-base-uncased")
            self.assertEqual(r.model_id, "google-bert/bert-base-uncased")
            self.assertEqual(r.checkpoint_stage, "finetuned")
            self.assertEqual(r.finetuning_seed, 42)

    def test_pretrained_rows_have_no_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_extraction(tmp, "pretrained", None)
            rows = evaluate_checkpoint(tmp, CFG, save_samples=False)
        self.assertTrue(all(r.finetuning_seed is None for r in rows))


if __name__ == "__main__":
    unittest.main()
