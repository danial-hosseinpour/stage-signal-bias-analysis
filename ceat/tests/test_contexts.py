"""The frozen context set: integrity, the hard C_min floor, and screening behaviour."""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from ceat import contexts
from ceat.contexts import Context, ContextSetError


def write_set(tmp, mapping):
    path = os.path.join(tmp, "frozen.json")
    with open(path, "w") as f:
        json.dump({wd: [{"context_id": i, "window": w, "char_span": list(s)}
                        for i, (w, s) in enumerate(items)] for wd, items in mapping.items()}, f)
    return path


class TestContextSetIntegrity(unittest.TestCase):
    def test_loads_and_preserves_ids_and_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_set(tmp, {"office": [("my office today", (3, 9))] * 3})
            got = contexts.load_context_set(p, ["office"], expect=3)
            self.assertEqual(len(got["office"]), 3)
            self.assertEqual(got["office"][0].char_span, (3, 9))
            self.assertEqual(got["office"][2].context_id, 2)

    def test_hard_floor_aborts_on_a_thin_stimulus(self):
        """C_min == C: a short pool stops the run instead of reducing C."""
        with tempfile.TemporaryDirectory() as tmp:
            p = write_set(tmp, {"office": [("my office today", (3, 9))] * 999})
            with self.assertRaises(ContextSetError) as cm:
                contexts.load_context_set(p, ["office"], expect=1000)
            self.assertIn("999", str(cm.exception))
            self.assertIn("C_min", str(cm.exception))

    def test_missing_stimulus_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_set(tmp, {"office": [("my office today", (3, 9))]})
            with self.assertRaises(ContextSetError):
                contexts.load_context_set(p, ["office", "career"], expect=1)


class TestPoolCensus(unittest.TestCase):
    def test_counts_duplicates_without_removing_them(self):
        """Duplicates are reported, never filtered."""
        pool = {"office": ["my office today"] * 4 + ["a different office line here"]}
        rows = contexts.count_pool(pool, ["office"])["office"]
        self.assertEqual(rows["n_contexts"], 5)
        self.assertEqual(rows["n_unique_contexts"], 2)
        self.assertEqual(rows["n_exact_duplicates"], 3)
        self.assertEqual(rows["n_locatable"], 5)

    def test_unlocatable_contexts_get_a_reason(self):
        pool = {"office": ["my office today", "no relevant word here at all"]}
        rows = contexts.count_pool(pool, ["office"])["office"]
        self.assertEqual(rows["n_locatable"], 1)
        self.assertEqual(rows["unlocatable_reasons"], {"stimulus_not_a_whitespace_token": 1})


class TestScreening(unittest.TestCase):
    def _tok(self, mid):
        from transformers import AutoTokenizer
        try:
            return AutoTokenizer.from_pretrained(mid)
        except Exception:
            raise unittest.SkipTest(f"{mid} not cached")

    def test_keeps_only_contexts_that_pass_every_tokenizer(self):
        toks = {m: self._tok(m) for m in ("google-bert/bert-base-uncased",
                                          "FacebookAI/xlm-roberta-base")}
        pool = {"office": ["my new office is quite nice",           # fine
                           "nothing relevant in this line at all",  # stimulus absent
                           "the office was closed all day today"]}  # fine
        frozen, report = contexts.build_context_set(pool, ["office"], toks, candidates=10, target=5)
        self.assertEqual(len(frozen["office"]), 2)
        self.assertEqual(report["office"]["rejections"],
                         {"prep::stimulus_not_a_whitespace_token": 1})
        self.assertFalse(report["office"]["target_met"])

    def test_stops_at_the_target(self):
        toks = {"google-bert/bert-base-uncased": self._tok("google-bert/bert-base-uncased")}
        pool = {"office": ["my new office is quite nice"] * 50}
        frozen, report = contexts.build_context_set(pool, ["office"], toks, candidates=50, target=7)
        self.assertEqual(len(frozen["office"]), 7)
        self.assertEqual(report["office"]["candidates_examined"], 7)

    def test_insufficient_pool_is_reported_not_hidden(self):
        toks = {"google-bert/bert-base-uncased": self._tok("google-bert/bert-base-uncased")}
        pool = {"office": ["my new office is quite nice"] * 3}
        frozen, report = contexts.build_context_set(pool, ["office"], toks, candidates=100, target=10)
        self.assertEqual(len(frozen["office"]), 3)
        self.assertFalse(report["office"]["target_met"])

    def test_screening_is_deterministic(self):
        toks = {"google-bert/bert-base-uncased": self._tok("google-bert/bert-base-uncased")}
        pool = {"office": [f"context number {i} mentions the office here" for i in range(20)]}
        a, _ = contexts.build_context_set(pool, ["office"], toks, 20, 5)
        b, _ = contexts.build_context_set(pool, ["office"], toks, 20, 5)
        self.assertEqual([c.context_id for c in a["office"]], [c.context_id for c in b["office"]])


if __name__ == "__main__":
    unittest.main()
