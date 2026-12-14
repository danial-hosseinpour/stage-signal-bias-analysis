import unittest

import numpy as np
import pandas as pd

from _util import labels
from civil_comments import final_check as fc
from civil_comments import splitting as sp


def frame(texts, targets):
    n = len(texts)
    return pd.DataFrame({"id": np.arange(n), "target": targets, "comment_text": texts,
                         "male": np.nan, "female": np.nan,
                         "identity_annotator_count": 0.0})


class TestDuplicates(unittest.TestCase):
    # groups: "a" train+test agreeing; "b" train+dev conflicting; "c" in all three, one
    # conflicting copy in test; "d" within train only, same label, different raw target.
    TEXTS = ["a", "a", "b", "b", "c", "c", "c", "d", "d", "u1", "u2"]
    TARGETS = [0.0, 0.1, 0.9, 0.2, 0.0, 0.0, 0.7, 0.6, 0.8, 0.0, 0.0]
    SPLIT = np.array(["train", "test", "train", "dev", "train", "dev", "test", "train", "train",
                      "dev", "test"], dtype=object)

    @classmethod
    def setUpClass(cls):
        raw = frame(cls.TEXTS, cls.TARGETS)
        cls.d, cls.detail = fc.duplicate_checks(raw, labels(raw), cls.SPLIT)

    def test_group_counts(self):
        self.assertEqual(self.d["groups"], 4)
        self.assertEqual(self.d["rows_in_groups"], 9)
        self.assertEqual(self.d["groups_within_one_split"], 1)
        self.assertEqual(self.d["groups_crossing_splits"], 3)
        self.assertEqual(self.d["groups_in_all_three_splits"], 1)

    def test_pairs_and_conflicts_across_pair(self):
        p = self.d["pairs"]
        self.assertEqual(p["train_dev"]["groups_crossing"], 2)            # b, c
        self.assertEqual(p["train_dev"]["groups_conflicting_binary_label_across_the_pair"], 1)
        self.assertEqual(p["train_test"]["groups_crossing"], 2)           # a, c
        self.assertEqual(p["train_test"]["groups_conflicting_binary_label_across_the_pair"], 1)
        self.assertEqual(p["dev_test"]["groups_crossing"], 1)             # c
        self.assertEqual(p["dev_test"]["groups_conflicting_binary_label_across_the_pair"], 1)

    def test_label_agreement(self):
        a = self.d["labels_all_groups"]
        self.assertEqual(a["groups_conflicting_binary_label"], 2)          # b, c
        self.assertEqual(a["groups_identical_raw_target"], 0)
        self.assertEqual(a["groups_all_toxic"], 1)                         # d
        w = self.d["labels_within_split_groups"]
        self.assertEqual((w["groups"], w["groups_conflicting_binary_label"]), (1, 0))

    def test_exposure(self):
        e = self.d["evaluation_exposure"]
        self.assertEqual(e["test"]["rows_with_text_in_train"], 2)          # a, c
        self.assertEqual(e["test"]["rows_whose_label_differs_from_some_train_copy"], 1)
        self.assertEqual(e["dev"]["rows_with_text_in_train"], 2)           # b, c
        self.assertEqual(e["dev"]["rows_whose_label_differs_from_some_train_copy"], 1)

    def test_detail_has_no_comment_text(self):
        self.assertEqual(len(self.detail), 3)
        self.assertNotIn("comment_text", self.detail.columns)


class TestIds(unittest.TestCase):
    def test_overlap_and_repeat_detected(self):
        ids = pd.Series([1, 2, 3, 3])
        r = fc.id_checks(ids, np.array(["train", "dev", "train", "test"], dtype=object))
        self.assertFalse(r["every_id_exactly_once"])
        self.assertFalse(r["disjoint"])
        self.assertEqual(r["pairwise_id_intersection"]["train_test"], 1)

    def test_clean_split_passes(self):
        r = fc.id_checks(pd.Series([1, 2, 3]), np.array(["train", "dev", "test"], dtype=object))
        self.assertTrue(r["every_id_exactly_once"] and r["disjoint"])

    def test_audit_mismatch_reported(self):
        c = pd.DataFrame({"split": ["test"], "population": ["male"], "class": ["toxic"],
                          "count": [5]})
        ref = c.assign(count=[6], strategy="C")
        self.assertEqual(len(fc.compare_with_audit(c, ref, "C")["mismatches"]), 1)
        self.assertEqual(fc.compare_with_audit(c, c.assign(strategy="C"), "C")["mismatches"],
                         [])


if __name__ == "__main__":
    unittest.main()
