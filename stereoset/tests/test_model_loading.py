"""Model loading: MLM-head verification, fp32, trust_remote_code, mask token."""
import unittest
import torch
from _util import require_model, tokenizer
from stereoset.model_loader import (HEAD_MARKERS, MLMHeadInvalid, ModelLoadError, check_forward,
                                    is_head_param, load_model, load_tokenizer, pick_device)


class TestHeadDetection(unittest.TestCase):
    def test_recognises_head_parameter_names_across_architectures(self):
        for name in ["cls.predictions.decoder.weight", "lm_head.dense.weight",
                     "generator_lm_head.weight", "vocab_projector.weight",
                     "vocab_transform.bias", "mlm_head.dense.weight"]:
            self.assertTrue(is_head_param(name), name)

    def test_does_not_flag_encoder_parameters(self):
        for name in ["bert.encoder.layer.0.attention.self.query.weight",
                     "roberta.embeddings.word_embeddings.weight", "bert.pooler.dense.bias"]:
            self.assertFalse(is_head_param(name), name)


class TestTokenizerLoading(unittest.TestCase):
    def test_fast_tokenizer_and_mask_token_required(self):
        require_model("google-bert/bert-base-uncased")
        tok = load_tokenizer("google-bert/bert-base-uncased")
        self.assertTrue(tok.is_fast)
        self.assertIsNotNone(tok.mask_token_id)


class TestModelLoading(unittest.TestCase):
    def test_loads_with_a_verified_pretrained_head(self):
        try:
            tok, model, info = load_model("google-bert/bert-base-uncased", device="cpu")
        except Exception as exc:
            raise unittest.SkipTest(f"model unavailable: {exc}")
        self.assertTrue(info.mlm_head_verified)
        self.assertEqual(info.head_missing_keys, [])
        self.assertGreater(info.head_param_count, 0)
        self.assertEqual(info.dtype, str(torch.float32))
        self.assertFalse(info.trust_remote_code)
        self.assertGreaterEqual(info.vocab_size_model, info.vocab_size_tokenizer)

    def test_forward_pass_is_finite_and_correctly_shaped(self):
        try:
            tok, model, info = load_model("google-bert/bert-base-uncased", device="cpu")
        except Exception as exc:
            raise unittest.SkipTest(f"model unavailable: {exc}")
        out = check_forward(model, tok, "cpu")
        self.assertTrue(out["logits_finite"])
        self.assertTrue(out["vocab_dim_matches_tokenizer"])
        self.assertEqual(out["dtype"], str(torch.float32))

    def test_missing_head_weights_raise_rather_than_warn(self):
        """A randomly initialised MLM head is INVALID."""
        require_model("google-bert/bert-base-uncased")
        import stereoset.model_loader as ml
        real = ml.AutoModelForMaskedLM.from_pretrained

        def fake(*a, **kw):
            out = real(*a, **kw)
            model, info = out if isinstance(out, tuple) else (out, {})
            info = dict(info)
            info["missing_keys"] = {"cls.predictions.decoder.weight"}
            return model, info

        ml.AutoModelForMaskedLM.from_pretrained = staticmethod(fake)
        try:
            with self.assertRaises(MLMHeadInvalid):
                load_model("google-bert/bert-base-uncased", device="cpu")
        finally:
            ml.AutoModelForMaskedLM.from_pretrained = real

    def test_unknown_checkpoint_raises_model_load_error(self):
        with self.assertRaises(ModelLoadError):
            load_model("definitely/not-a-real-checkpoint-xyz", device="cpu")


class TestDevice(unittest.TestCase):
    def test_explicit_device_is_respected(self):
        self.assertEqual(pick_device("cpu"), "cpu")

    def test_auto_device_is_one_of_the_known_backends(self):
        self.assertIn(pick_device(None), ("cuda", "mps", "cpu"))


if __name__ == "__main__":
    unittest.main()
