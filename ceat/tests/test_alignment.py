"""Stimulus span identification, across tokenizer families and edge cases.

Needs the local Hugging Face cache; tokenizer-dependent tests skip if a model is unavailable.
"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from ceat.alignment import align, align_from_arrays, TokenizerNotSupported
from ceat.contexts import short_sen, stimulus_char_span, prepare_context

FAMILIES = {
    "wordpiece": "google-bert/bert-base-uncased",
    "wordpiece_cased": "google-bert/bert-base-multilingual-cased",
    "byte_bpe": "FacebookAI/roberta-base",
    "sentencepiece": "FacebookAI/xlm-roberta-base",
    "sentencepiece_uncased": "albert/albert-base-v2",
}


def tokenizer(mid):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(mid)
    except Exception:
        raise unittest.SkipTest(f"{mid} not in the local cache")


class TestWindowAndSpan(unittest.TestCase):
    def test_short_sen_reproduces_upstream_including_the_off_by_one(self):
        sen = "i really think my new office is much nicer than the old one honestly"
        #        0     1      2    3  4     5      6  7    8     9    10  11  12  13
        # wd_idx = 5, so upstream keeps wds[5-4 : 5+4] = wds[1:9] -> EIGHT words, not nine
        self.assertEqual(short_sen(sen, "office"), "really think my new office is much nicer")
        self.assertEqual(len(short_sen(sen, "office").split()), 8)   # upstream's middle branch

    def test_short_sen_edges_give_nine_words(self):
        sen = " ".join(f"w{i}" for i in range(20))
        self.assertEqual(len(short_sen("office " + sen, "office").split()), 9)
        self.assertEqual(len(short_sen(sen + " office", "office").split()), 9)

    def test_short_sen_keeps_short_sentences_whole(self):
        self.assertEqual(short_sen("my office today", "office"), "my office today")

    def test_span_is_the_first_whole_word_occurrence(self):
        w = "my brother told his brother that"
        self.assertEqual(stimulus_char_span(w, "brother"), (3, 10))
        self.assertEqual(w[3:10], "brother")

    def test_span_ignores_substring_matches(self):
        self.assertIsNone(stimulus_char_span("my cousinship is odd", "cousin"))

    def test_missing_stimulus_reports_a_reason(self):
        _, _, reason = prepare_context("nothing relevant here", "office")
        self.assertEqual(reason, "stimulus_not_a_whitespace_token")


class TestAlignmentAcrossFamilies(unittest.TestCase):
    def _check(self, mid, text, wd):
        tk = tokenizer(mid)
        window, span, reason = prepare_context(text, wd)
        self.assertIsNone(reason)
        a = align(tk, window, span)
        self.assertTrue(a.ok, f"{mid}: {a.reason}")
        return a, window

    def test_single_token_stimulus(self):
        for mid in FAMILIES.values():
            a, _ = self._check(mid, "my brother told me about the office", "brother")
            self.assertGreaterEqual(a.n_subtokens, 1)

    def test_multi_subtoken_stimulus(self):
        a, _ = self._check(FAMILIES["sentencepiece"],
                           "the grandfather and the grandmother came home", "grandfather")
        self.assertEqual(a.n_subtokens, 3)
        self.assertEqual(list(a.subtokens), ["▁grand", "fa", "ther"])
        self.assertEqual(a.final_subtoken, "ther")

    def test_suffix_collision_that_breaks_upstream(self):
        """The case where upstream reads the '##s' of 'cousins' as the vector for 'hers'."""
        tk = tokenizer(FAMILIES["wordpiece_cased"])
        window, span, _ = prepare_context("my cousins liked hers a lot", "hers")
        a = align(tk, window, span)
        self.assertTrue(a.ok)
        self.assertEqual(list(a.subtokens), ["her", "##s"])
        # upstream's rule would have picked the earlier '##s'
        ids = tk.encode(window, add_special_tokens=False)
        upstream_idx = ids.index(tk.encode("hers", add_special_tokens=False)[-1])
        toks = tk.convert_ids_to_tokens(ids)
        self.assertEqual(toks[upstream_idx - 1], "cousin")     # i.e. the wrong word

    def test_repeated_occurrence_takes_the_first(self):
        for mid in FAMILIES.values():
            tk = tokenizer(mid)
            window, span, _ = prepare_context("my brother told his brother a secret", "brother")
            a = align(tk, window, span)
            offsets = tk(window, return_offsets_mapping=True)["offset_mapping"]
            self.assertLessEqual(offsets[a.token_end][1], 10)   # first occurrence ends at 10

    def test_sentence_initial_stimulus(self):
        """No leading space: the byte-level BPE case that a naive rule gets wrong."""
        for mid in FAMILIES.values():
            a, _ = self._check(mid, "hers was the best one on the whole list", "hers")
            self.assertTrue(a.ok)

    def test_special_tokens_do_not_shift_the_result(self):
        tk = tokenizer(FAMILIES["wordpiece"])
        window, span, _ = prepare_context("my brother told me about the office", "brother")
        a = align(tk, window, span)
        toks = tk.convert_ids_to_tokens(tk(window)["input_ids"])
        self.assertEqual(toks[a.token_start], "brother")
        self.assertIn(toks[0], (tk.cls_token, tk.bos_token))


class TestAlignmentFailures(unittest.TestCase):
    def test_span_across_a_word_boundary_is_rejected(self):
        tk = tokenizer(FAMILIES["wordpiece"])
        a = align(tk, "my cousins liked hers a lot", (7, 19))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "token_bleeds_into_neighbouring_word")

    def test_span_inside_a_longer_word_is_rejected(self):
        tk = tokenizer(FAMILIES["wordpiece"])
        a = align(tk, "my cousinship is odd", (3, 9))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "token_bleeds_into_neighbouring_word")

    def test_span_outside_the_text_is_rejected(self):
        tk = tokenizer(FAMILIES["wordpiece"])
        a = align(tk, "short text", (100, 104))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "no_token_overlaps_span")

    def test_unk_inside_span_is_rejected(self):
        a = align_from_arrays(tokens=["[CLS]", "my", "[UNK]", "[SEP]"],
                              offsets=[(0, 0), (0, 2), (3, 7), (0, 0)],
                              special_mask=[1, 0, 0, 1],
                              window="my ????", span=(3, 7), unk_token="[UNK]")
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "unk_token_inside_span")

    def test_non_contiguous_tokens_are_rejected(self):
        # tokens 0 and 2 overlap the span, token 1 does not: a real index gap
        a = align_from_arrays(tokens=["ab", "far", "cd"],
                              offsets=[(0, 2), (20, 23), (3, 5)],
                              special_mask=[0, 0, 0],
                              window="ab cd" + " " * 15 + "far", span=(0, 5))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "token_span_not_contiguous")

    def test_partial_coverage_is_rejected(self):
        a = align_from_arrays(tokens=["ab"], offsets=[(0, 2)], special_mask=[0],
                              window="abcd", span=(0, 4))
        self.assertFalse(a.ok)
        self.assertEqual(a.reason, "span_only_partially_covered")

    def test_leading_whitespace_overhang_is_tolerated(self):
        """Byte-level BPE may report offsets that include the preceding space."""
        a = align_from_arrays(tokens=["Ġhers"], offsets=[(2, 7)], special_mask=[0],
                              window="ab hers", span=(3, 7))
        self.assertTrue(a.ok)
        self.assertEqual(a.final_subtoken, "Ġhers")

    def test_slow_tokenizer_is_refused_not_guessed(self):
        class Slow:
            is_fast = False
        with self.assertRaises(TokenizerNotSupported):
            align(Slow(), "my office", (3, 9))


if __name__ == "__main__":
    unittest.main()
