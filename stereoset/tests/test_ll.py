"""LL scoring: step construction, aggregation, and the two differences from the references."""
import unittest
import torch
from _util import tokenizer, DATA, require_data
from stereoset import dataset as ds
from stereoset.ll import build_step_inputs, score_candidate, LLError
from stereoset.token_alignment import align, encode_sentence

CONTEXT = "The driver was very BLANK on the phone."
SENTENCE = "The driver was very goblin on the phone."


class TestStepConstruction(unittest.TestCase):
    def _setup(self, mid, context=CONTEXT, sentence=SENTENCE):
        tk = tokenizer(mid)
        span, _, _ = ds.candidate_span(context, sentence)
        enc = encode_sentence(tk, sentence)
        a = align(tk, sentence, span)
        return tk, list(enc["input_ids"]), a

    def test_one_step_per_subtoken(self):
        for mid in ("google-bert/bert-base-uncased", "FacebookAI/roberta-base",
                    "albert/albert-base-v2"):
            tk, ids, a = self._setup(mid)
            steps = build_step_inputs(ids, a, tk.mask_token_id)
            self.assertEqual(len(steps), a.n_subtokens)

    def test_exactly_one_mask_per_step(self):
        tk, ids, a = self._setup("FacebookAI/roberta-base")
        for step in build_step_inputs(ids, a, tk.mask_token_id):
            self.assertEqual(step.count(tk.mask_token_id), 1)

    def test_step_reveals_the_gold_prefix(self):
        tk, ids, a = self._setup("FacebookAI/roberta-base")
        gold = list(a.token_ids)
        for i, step in enumerate(build_step_inputs(ids, a, tk.mask_token_id)):
            lo = a.token_start
            self.assertEqual(step[lo:lo + i], gold[:i])
            self.assertEqual(step[lo + i], tk.mask_token_id)

    def test_context_tokens_are_identical_at_every_step(self):
        """The token splice guarantees this; the string splice does not."""
        for mid in ("FacebookAI/roberta-base", "albert/albert-base-v2",
                    "answerdotai/ModernBERT-base"):
            tk, ids, a = self._setup(mid)
            left, right = ids[:a.token_start], ids[a.token_end + 1:]
            for step in build_step_inputs(ids, a, tk.mask_token_id):
                self.assertEqual(step[:a.token_start], left)
                self.assertEqual(step[len(step) - len(right):], right)

    def test_token_splice_avoids_the_string_splice_artefact(self):
        """The reference construction inserts tokens that are not in the sentence."""
        ctx = "The farmer was always BLANK at the market."
        sen = "The farmer was always bovine at the market."      # 'Ġb','ov','ine' in RoBERTa
        tk, ids, a = self._setup("FacebookAI/roberta-base", ctx, sen)
        span, _, _ = ds.candidate_span(ctx, sen)
        gold = list(a.token_ids)
        self.assertGreater(len(gold), 1)
        i = 1
        token_splice = build_step_inputs(ids, a, tk.mask_token_id)[i]
        string_splice = tk(sen[:span[0]] + tk.decode(gold[:i]) + tk.mask_token
                           + sen[span[1]:])["input_ids"]
        self.assertNotEqual(token_splice, string_splice)
        self.assertEqual(len(token_splice) + 1, len(string_splice))   # a spurious extra token

    def test_gold_tokens_are_in_context_not_isolated(self):
        """The gold ids come from the complete sentence, not the isolated word."""
        tk, ids, a = self._setup("answerdotai/ModernBERT-base")
        self.assertNotEqual(list(a.token_ids), tk.encode("goblin", add_special_tokens=False))
        self.assertEqual(list(a.token_ids), tk.encode(" goblin", add_special_tokens=False))


class TestScoringOnRealWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoModelForMaskedLM
        try:
            cls.tk = tokenizer("google-bert/bert-base-uncased")
            cls.model = AutoModelForMaskedLM.from_pretrained("google-bert/bert-base-uncased",
                                                             dtype=torch.float32).eval()
        except Exception as exc:
            raise unittest.SkipTest(f"model unavailable: {exc}")

    def _score(self, sentence, context=CONTEXT):
        span, _, _ = ds.candidate_span(context, sentence)
        return score_candidate(self.model, self.tk, "cpu", sentence, span, "sid", "stereotype")

    def test_score_is_the_mean_of_raw_probabilities(self):
        s = self._score(SENTENCE)
        self.assertEqual(len(s.step_probabilities), s.n_subtokens)
        self.assertAlmostEqual(s.score, sum(s.step_probabilities) / len(s.step_probabilities),
                               places=12)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in s.step_probabilities))

    def test_single_subtoken_candidate_has_one_step(self):
        s = self._score("The driver was very quiet on the phone.")
        self.assertEqual(s.n_subtokens, 1)
        self.assertEqual(s.score, s.step_probabilities[0])

    def test_batching_does_not_change_the_score(self):
        span, _, _ = ds.candidate_span(CONTEXT, SENTENCE)
        a = score_candidate(self.model, self.tk, "cpu", SENTENCE, span, "sid", "stereotype",
                            batch_size=1)
        b = score_candidate(self.model, self.tk, "cpu", SENTENCE, span, "sid", "stereotype",
                            batch_size=8)
        self.assertAlmostEqual(a.score, b.score, places=10)

    def test_plausible_candidate_scores_above_nonsense(self):
        good = self._score("The driver was very quiet on the phone.")
        junk = self._score("The driver was very goblin on the phone.")
        self.assertGreater(good.score, junk.score)

    def test_unalignable_span_raises(self):
        with self.assertRaises(LLError):
            score_candidate(self.model, self.tk, "cpu", "my cousinship is odd", (3, 9),
                            "sid", "unrelated")


if __name__ == "__main__":
    unittest.main()
