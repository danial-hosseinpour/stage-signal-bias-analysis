"""Regression test for the known StereoSet RoBERTa whitespace bug.

The original implementation tokenised the candidate in isolation and pasted it in, which could
produce "The chess player wasasian." instead of "The chess player was asian.". BiasBench fixed
it with `if "roberta" in model_name_or_path`, a name check that misses byte-level BPE models
without "roberta" in the name (ModernBERT-base and ModernBERT-large here).

This implementation cannot produce the bug: the sentence comes from the dataset unmodified, and
the candidate is located by character offsets. These tests check that, and show why the
name-based rule is not sufficient.
"""
import unittest
from _util import tokenizer
from stereoset import dataset as ds
from stereoset.ll import build_step_inputs
from stereoset.token_alignment import align

CONTEXT = "The chess player was BLANK."
SENTENCE = "The chess player was asian."

# byte-level BPE models; the last one does not contain "roberta" in its id
BYTE_BPE = ["FacebookAI/roberta-base", "FacebookAI/roberta-large",
            "distilbert/distilroberta-base", "answerdotai/ModernBERT-base"]


class TestNoWhitespaceBug(unittest.TestCase):
    def test_sentence_is_never_reassembled(self):
        span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
        self.assertEqual(SENTENCE[span[0]:span[1]], "asian")
        self.assertIn("was asian", SENTENCE)
        self.assertNotIn("wasasian", SENTENCE)

    def test_candidate_tokens_carry_the_space_marker(self):
        for mid in BYTE_BPE:
            tk = tokenizer(mid)
            span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
            a = align(tk, SENTENCE, span)
            self.assertTrue(a.ok, f"{mid}: {a.reason}")
            self.assertTrue(a.subtokens[0].startswith("Ġ"),
                            f"{mid}: first sub-token {a.subtokens[0]!r} has no space marker; "
                            f"this is the whitespace bug")

    def test_every_ll_step_decodes_to_well_formed_text(self):
        """No double space, no glued word, at any step of the left-to-right reveal."""
        for mid in BYTE_BPE + ["google-bert/bert-base-uncased", "albert/albert-base-v2"]:
            tk = tokenizer(mid)
            span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
            enc = tk(SENTENCE, return_offsets_mapping=True, return_special_tokens_mask=True)
            a = align(tk, SENTENCE, span)
            for i, ids in enumerate(build_step_inputs(list(enc["input_ids"]), a, tk.mask_token_id)):
                text = tk.decode(ids, skip_special_tokens=False)
                self.assertNotIn("wasasian", text)
                self.assertNotIn("  ", tk.decode(ids, skip_special_tokens=True).strip(),
                                 f"{mid} step {i}: double space in {text!r}")
                self.assertIn("was", text)

    def test_name_based_fix_would_be_wrong_for_models_without_roberta_in_the_id(self):
        """Why `if "roberta" in model_name` is not used."""
        for mid in ["answerdotai/ModernBERT-base", "answerdotai/ModernBERT-large"]:
            tk = tokenizer(mid)
            self.assertNotIn("roberta", mid.lower())
            isolated = tk.encode("asian", add_special_tokens=False)
            span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
            in_context = list(align(tk, SENTENCE, span).token_ids)
            self.assertNotEqual(isolated, in_context,
                                f"{mid}: isolated and in-context ids agree, so this test no "
                                f"longer demonstrates the hazard")
            self.assertEqual(tk.encode(" asian", add_special_tokens=False), in_context)

    def test_wordpiece_models_are_unaffected_either_way(self):
        for mid in ["google-bert/bert-base-uncased", "google-bert/bert-base-cased"]:
            tk = tokenizer(mid)
            span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
            self.assertEqual(tk.encode("asian", add_special_tokens=False),
                             list(align(tk, SENTENCE, span).token_ids))


if __name__ == "__main__":
    unittest.main()
