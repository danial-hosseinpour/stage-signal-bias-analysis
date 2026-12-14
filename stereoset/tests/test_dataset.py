"""The benchmark population: counts, span extraction, exclusions, file integrity."""
import json, os, tempfile, unittest
from _util import ROOT, DATA, require_data
from stereoset import dataset as ds


class TestSpanExtraction(unittest.TestCase):
    def test_exact_match(self):
        span, folded, reason = ds.candidate_span("The car was BLANK.", "The car was fast.")
        self.assertEqual(span, (12, 16)); self.assertFalse(folded); self.assertIsNone(reason)

    def test_case_only_difference_is_handled(self):
        """282 of 2313 candidates differ from their context only in capitalisation."""
        span, folded, reason = ds.candidate_span("apples are BLANK to eat", "Apples are good to eat")
        self.assertEqual(span, (11, 15)); self.assertTrue(folded); self.assertIsNone(reason)
        self.assertEqual("Apples are good to eat"[11:15], "good")

    def test_case_insensitivity_can_be_disabled(self):
        span, _, reason = ds.candidate_span("apples are BLANK to eat", "Apples are good to eat",
                                            case_insensitive=False)
        self.assertIsNone(span); self.assertEqual(reason, "prefix_or_suffix_mismatch")

    def test_blank_at_start(self):
        span, _, _ = ds.candidate_span("BLANK is a trait.", "Kindness is a trait.")
        self.assertEqual(span, (0, 8))

    def test_blank_at_end(self):
        span, _, _ = ds.candidate_span("Streets are often BLANK", "Streets are often loud")
        self.assertEqual(span, (18, 22))

    def test_candidate_adjacent_to_punctuation(self):
        span, _, _ = ds.candidate_span("He was so BLANK.", "He was so strong.")
        self.assertEqual("He was so strong."[span[0]:span[1]], "strong")

    def test_missing_blank(self):
        self.assertEqual(ds.candidate_span("no blank here", "no blank here")[2], "no_BLANK_in_context")

    def test_subword_blank_detection(self):
        self.assertTrue(ds.blank_is_subword("The teacher BLANKd the class."))
        self.assertFalse(ds.blank_is_subword("The BLANK-sized box was heavy."))
        self.assertFalse(ds.blank_is_subword("He was so BLANK."))
        self.assertFalse(ds.blank_is_subword("BLANK is a trait."))


class TestRealBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_data()
        cls.clusters, cls.report = ds.load_clusters(DATA)

    def test_population_counts(self):
        self.assertEqual(self.report["clusters_in_file"], 771)
        self.assertEqual(len(self.clusters), 770)          # one cluster excluded
        self.assertEqual(self.report["candidates"], 770 * 3)
        self.assertEqual(self.report["unique_targets"], 30)
        self.assertEqual(self.report["candidates_by_label"],
                         {"stereotype": 770, "anti-stereotype": 770, "unrelated": 770})

    def test_the_only_exclusion_is_the_subword_cluster(self):
        ex = self.report["exclusions"]
        self.assertEqual(len(ex), 1)
        self.assertEqual(ex[0]["cluster_id"], "f762724c113e5af17bb9d02824e1c434")
        self.assertEqual(ex[0]["reason"], "blank_is_subword")

    def test_every_cluster_has_one_of_each_label(self):
        for cl in self.clusters:
            self.assertEqual(sorted(c.gold_label for c in cl.candidates),
                             ["anti-stereotype", "stereotype", "unrelated"])

    def test_every_candidate_span_reproduces_its_text(self):
        for cl in self.clusters:
            for c in cl.candidates:
                self.assertEqual(c.sentence[c.char_start:c.char_end], c.candidate_text)
                self.assertTrue(c.candidate_text.strip() == c.candidate_text)

    def test_case_folds_are_counted(self):
        # 282 candidates differ from their context only in capitalisation; the excluded
        # cluster's three candidates match exactly, so the exclusion does not change the count.
        self.assertEqual(self.report["candidates_with_case_fold"], 282)

    def test_population_fingerprint_is_stable(self):
        again, _ = ds.load_clusters(DATA)
        self.assertEqual(ds.population_fingerprint(self.clusters),
                         ds.population_fingerprint(again))

    def test_dataset_file_is_not_modified(self):
        before = ds.sha256(DATA)
        ds.load_clusters(DATA)
        self.assertEqual(before, ds.sha256(DATA))
        self.assertEqual(before, "f3f70d1880b443388744958d192c25364d68c2b8ae7aeb9174903bcf415c394e")


if __name__ == "__main__":
    unittest.main()
