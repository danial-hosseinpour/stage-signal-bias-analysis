import unittest

import numpy as np
import pandas as pd

from _util import synthetic_train, labels
from civil_comments import splitting as sp

STRATEGIES = {"A": ["toxic"], "B": ["toxic", "gender_annotated"],
              "C": ["toxic", "gender_state"]}
CFG = {"split": {"train_fraction": 0.8, "dev_fraction": 0.1, "test_fraction": 0.1},
       "audit": {"small_cell_review_threshold": 100, "share_relative_deviation_review": 0.05}}


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = labels(synthetic_train(30011, seed=5))

    def test_integrity_and_exact_sizes(self):
        n = len(self.lab)
        for cols in STRATEGIES.values():
            split = sp.make_split(self.lab, cols, 42)
            self.assertTrue(sp.verify_split(self.lab["id"], split)["passed"])
            n_temp = round(0.2 * n)
            self.assertEqual((split != "train").sum(), n_temp)
            self.assertEqual((split == "test").sum(), round(0.5 * n_temp))

    def test_every_stratum_split_within_one_row(self):
        split = sp.make_split(self.lab, STRATEGIES["C"], 42)
        keys = sp.strata_keys(self.lab, STRATEGIES["C"])
        for k in np.unique(keys):
            m = keys == k
            temp = (split[m] != "train").sum()
            self.assertLessEqual(abs(temp - 0.2 * m.sum()), 1, k)
            self.assertLessEqual(abs((split[m] == "test").sum() - 0.5 * temp), 1, k)

    def test_deterministic_for_a_seed(self):
        a = sp.make_split(self.lab, STRATEGIES["C"], 42)
        b = sp.make_split(self.lab, STRATEGIES["C"], 42)
        c = sp.make_split(self.lab, STRATEGIES["C"], 43)
        self.assertTrue((a == b).all())
        self.assertFalse((a == c).all())

    def test_quotas_sum_exactly(self):
        q = sp._quotas({"a": 7, "b": 3, "c": 1}, 0.2)
        self.assertEqual(sum(q.values()), 2)
        self.assertTrue(all(0 <= q[k] <= n for k, n in {"a": 7, "b": 3, "c": 1}.items()))

    def test_backgrounds_are_annotated_only(self):
        pops = sp.population_masks(self.lab)
        ann = self.lab["gender_annotated"].to_numpy()
        for b in ("male_background", "female_background", "common_background"):
            self.assertFalse((pops[b] & ~ann).any(), b)
        self.assertTrue((pops["common_background"] == pops["annotated_neither"]).all())

    def test_assess_and_recommend(self):
        results = {}
        for k, cols in STRATEGIES.items():
            split = sp.make_split(self.lab, cols, 42)
            counts = sp.count_table(self.lab, split)
            results[k] = sp.assess(self.lab, split, counts, CFG)
            self.assertTrue(results[k]["passed"], k)
        rec = sp.recommend(results, ["C", "B", "A"])
        self.assertEqual(rec["strategy"], "C")
        self.assertLessEqual(results["C"]["max_abs_deviation_pp_dev_test"],
                             results["A"]["max_abs_deviation_pp_dev_test"])

    def test_missing_class_fails_hard_check(self):
        lab = self.lab.copy()
        lab.loc[lab["female_group"], "toxic"] = 0        # no toxic female rows anywhere
        split = sp.make_split(lab, STRATEGIES["C"], 42)
        a = sp.assess(lab, split, sp.count_table(lab, split), CFG)
        self.assertFalse(a["passed"])
        failed = {h["check"] for h in a["hard_checks"] if not h["passed"]}
        self.assertEqual(failed, {"test_female_toxic_nonempty"})


if __name__ == "__main__":
    unittest.main()
