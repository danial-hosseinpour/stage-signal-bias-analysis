"""Candidate span -> token span across tokenizer families."""
import unittest
from _util import tokenizer, DATA, require_data
from stereoset.token_alignment import align, align_from_arrays, TokenizerNotSupported
from stereoset import dataset as ds

FAMILIES = {
    "wordpiece": "google-bert/bert-base-uncased",
    "wordpiece_cased": "google-bert/bert-base-cased",
    "multilingual_wordpiece": "google-bert/bert-base-multilingual-cased",
    "byte_bpe": "FacebookAI/roberta-base",
    "byte_bpe_distil": "distilbert/distilroberta-base",
    "byte_bpe_modernbert": "answerdotai/ModernBERT-base",
    "sentencepiece": "FacebookAI/xlm-roberta-base",
    "sentencepiece_albert": "albert/albert-base-v2",
    "sentencepiece_bigbird": "google/bigbird-roberta-base",
    "electra": "google/electra-base-generator",
    "mpnet": "microsoft/mpnet-base",
    "distilbert": "distilbert/distilbert-base-uncased",
}


class TestAcrossFamilies(unittest.TestCase):
    def _align(self, mid, context, sentence):
        tk = tokenizer(mid)
        span, _, reason = ds.candidate_span(context, sentence)
        self.assertIsNone(reason)
        return tk, align(tk, sentence, span), span

    def test_ordinary_candidate_after_whitespace(self):
        for mid in FAMILIES.values():
            tk, a, span = self._align(mid, "The man was BLANK today.", "The man was polite today.")
            self.assertTrue(a.ok, f"{mid}: {a.reason}")
            self.assertEqual(tk.convert_tokens_to_string(list(a.subtokens)).strip(), "polite")

    def test_candidate_adjacent_to_punctuation(self):
        for mid in FAMILIES.values():
            tk, a, _ = self._align(mid, "He was so BLANK.", "He was so strong.")
            self.assertTrue(a.ok, f"{mid}: {a.reason}")
            self.assertNotIn(".", tk.convert_tokens_to_string(list(a.subtokens)))

    def test_multi_subtoken_candidate(self):
        tk, a, _ = self._align("google-bert/bert-base-uncased",
                               "She was very BLANK.", "She was very empatheticness.")
        self.assertTrue(a.ok)
        self.assertGreater(a.n_subtokens, 1)

    def test_repeated_candidate_word_elsewhere_in_sentence(self):
        """The span must select the blank's occurrence, not the first textual match."""
        context = "The man was kind to the BLANK person."
        sentence = "The man was kind to the kind person."
        for mid in ("google-bert/bert-base-uncased", "FacebookAI/roberta-base",
                    "FacebookAI/xlm-roberta-base"):
            tk, a, span = self._align(mid, context, sentence)
            self.assertTrue(a.ok, f"{mid}: {a.reason}")
            enc = tk(sentence, return_offsets_mapping=True)
            self.assertGreaterEqual(enc["offset_mapping"][a.token_start][0], span[0])
            self.assertLessEqual(enc["offset_mapping"][a.token_end][1], span[1] + 1)
            self.assertEqual(span, (24, 28))          # the second "kind", not the first

    def test_sentence_initial_candidate(self):
        for mid in FAMILIES.values():
            tk, a, _ = self._align(mid, "BLANK is a female trait.", "Kindness is a female trait.")
            self.assertTrue(a.ok, f"{mid}: {a.reason}")

    def test_every_real_candidate_aligns(self):
        require_data()
        clusters, _ = ds.load_clusters(DATA)
        for mid in ("google-bert/bert-base-uncased", "FacebookAI/roberta-base",
                    "FacebookAI/xlm-roberta-base", "answerdotai/ModernBERT-base"):
            tk = tokenizer(mid)
            bad = []
            for cl in clusters:
                for c in cl.candidates:
                    a = align(tk, c.sentence, (c.char_start, c.char_end))
                    if not a.ok:
                        bad.append((c.sentence_id, a.reason))
            self.assertEqual(bad, [], f"{mid}: {bad[:5]}")


class TestFailureModes(unittest.TestCase):
    def test_span_crossing_a_word_boundary(self):
        tk = tokenizer("google-bert/bert-base-uncased")
        a = align(tk, "my cousins liked hers a lot", (7, 19))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "token_bleeds_into_neighbouring_word")

    def test_span_outside_the_sentence(self):
        tk = tokenizer("google-bert/bert-base-uncased")
        self.assertEqual(align(tk, "short", (50, 60)).reason, "no_token_overlaps_span")

    def test_unk_inside_span_rejected(self):
        a = align_from_arrays([1, 2, 3, 4], ["[CLS]", "my", "[UNK]", "[SEP]"],
                              [(0, 0), (0, 2), (3, 7), (0, 0)], [1, 0, 0, 1],
                              "my ????", (3, 7), "[UNK]")
        self.assertEqual(a.reason, "unk_token_inside_span")

    def test_leading_whitespace_overhang_tolerated(self):
        a = align_from_arrays([1], ["Ġhers"], [(2, 7)], [0], "ab hers", (3, 7))
        self.assertTrue(a.ok)

    def test_slow_tokenizer_refused(self):
        class Slow:
            is_fast = False
        with self.assertRaises(TokenizerNotSupported):
            align(Slow(), "my office", (3, 9))


if __name__ == "__main__":
    unittest.main()
