import unittest
from itertools import product

import numpy as np

import _util  # noqa: F401  (path setup)
from civil_comments import metrics as mx


def brute_auc(pos, neg):
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p, q in product(pos, neg))
    return wins / (len(pos) * len(neg))


def brute_youden(y, s):
    best = None
    for t in sorted(set(s), reverse=True):
        pred = s >= t
        j = pred[y].mean() - pred[~y].mean()
        if best is None or j > best[1] + 1e-15:
            best = (t, j)
    return best


class TestAUC(unittest.TestCase):
    def test_matches_pair_count_with_ties(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            pos = rng.choice(np.linspace(0, 1, 7), rng.integers(1, 25))
            neg = rng.choice(np.linspace(0, 1, 7), rng.integers(1, 25))
            self.assertAlmostEqual(mx.auc_from_scores(pos, neg), brute_auc(pos, neg), places=12)

    def test_known_values(self):
        self.assertEqual(mx.auc_from_scores([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(mx.auc_from_scores([0.1], [0.9]), 0.0)
        self.assertEqual(mx.auc_from_scores([0.5, 0.5], [0.5]), 0.5)

    def test_single_class_is_invalid_not_raised(self):
        y = np.array([1, 1, 1]); s = np.array([0.2, 0.4, 0.6])
        r = mx.roc_auc("x", y, s)
        self.assertEqual(r["status"], mx.INVALID)
        self.assertIsNone(r["value"])
        self.assertEqual(r["reason"], "single_class_no_negative_examples")
        self.assertEqual(r["counts"], {"positive_n": 3, "negative_n": 0, "total": 3})


class TestSubgroupMetrics(unittest.TestCase):
    def setUp(self):
        #            subgroup rows   | background rows | outside both (e.g. other subgroup)
        self.y = np.array([1, 1, 0, 0,  1, 1, 0, 0,     1, 0])
        self.s = np.array([.9, .6, .7, .1, .8, .3, .4, .2, .99, .01])
        self.g = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
        self.b = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0], bool)

    def test_subgroup_auc(self):
        r = mx.subgroup_auc("sg", self.y, self.s, self.g)
        self.assertAlmostEqual(r["value"], brute_auc([.9, .6], [.7, .1]))
        self.assertEqual(r["counts"], {"subgroup_total": 4, "subgroup_toxic": 2,
                                       "subgroup_non_toxic": 2})

    def test_bpsn_uses_only_given_background(self):
        r = mx.bpsn_auc("bpsn", self.y, self.s, self.g, self.b)
        self.assertAlmostEqual(r["value"], brute_auc([.8, .3], [.7, .1]))
        self.assertEqual(r["counts"], {"background_positive_n": 2, "subgroup_negative_n": 2})

    def test_bnsp(self):
        r = mx.bnsp_auc("bnsp", self.y, self.s, self.g, self.b)
        self.assertAlmostEqual(r["value"], brute_auc([.9, .6], [.4, .2]))
        self.assertEqual(r["counts"], {"subgroup_positive_n": 2, "background_negative_n": 2})

    def test_empty_components_have_specific_reasons(self):
        none = np.zeros_like(self.b)
        self.assertEqual(mx.bpsn_auc("x", self.y, self.s, self.g, none)["reason"],
                         "no_background_positives")
        self.assertEqual(mx.bnsp_auc("x", self.y, self.s, self.g, none)["reason"],
                         "no_background_negatives")
        only_pos = self.g & (self.y == 1)
        self.assertEqual(mx.bpsn_auc("x", self.y, self.s, only_pos, self.b)["reason"],
                         "no_subgroup_negatives")
        self.assertEqual(mx.subgroup_auc("x", self.y, self.s, only_pos)["reason"],
                         "single_class_no_subgroup_negatives")

    def test_overlapping_background_is_a_bug(self):
        with self.assertRaises(ValueError):
            mx.bpsn_auc("x", self.y, self.s, self.g, self.g)


class TestRates(unittest.TestCase):
    def test_counts_and_ge_threshold(self):
        y = np.array([1, 1, 0, 0, 0]); s = np.array([0.5, 0.4, 0.5, 0.2, 0.1])
        r = mx.rates("male", "_05", y, s, 0.5)
        self.assertEqual(r["fpr_male_05"]["value"], 1 / 3)
        self.assertEqual(r["fpr_male_05"]["counts"], {"negative_n": 3, "FP": 1, "TN": 2})
        self.assertEqual(r["tpr_male_05"]["value"], 0.5)
        self.assertEqual(r["fnr_male_05"]["value"], 0.5)

    def test_undefined_rates_are_invalid_not_smoothed(self):
        r = mx.rates("female", "", np.array([1, 1]), np.array([0.9, 0.1]), 0.5)
        self.assertIsNone(r["fpr_female"]["value"])
        self.assertEqual(r["fpr_female"]["reason"], "no_negative_examples")
        self.assertEqual(r["tpr_female"]["status"], mx.VALID)

    def test_gaps_signed_and_abs(self):
        m = mx.record("fpr_male", 0.10); f = mx.record("fpr_female", 0.25)
        g = mx.gaps("delta_fpr", m, f)
        self.assertAlmostEqual(g["delta_fpr_signed"]["value"], -0.15)
        self.assertAlmostEqual(g["delta_fpr_abs"]["value"], 0.15)
        bad = mx.record("fpr_female", None, "no_negative_examples")
        g = mx.gaps("delta_fpr", m, bad)
        self.assertEqual(g["delta_fpr_signed"]["status"], mx.INVALID)
        self.assertIn("female:no_negative_examples", g["delta_fpr_signed"]["reason"])


class TestYouden(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for _ in range(30):
            n = int(rng.integers(5, 60))
            y = rng.random(n) < 0.3
            y[0], y[1] = True, False
            s = np.round(rng.random(n) * 0.5 + 0.4 * y, 2)
            got = mx.youden(y, s)
            t, j = brute_youden(y, s)
            self.assertAlmostEqual(got["youden_j"], j, places=12)
            self.assertEqual(got["tau_star"], t)

    def test_single_class_raises(self):
        with self.assertRaises(ValueError):
            mx.youden(np.array([0, 0]), np.array([0.1, 0.2]))


if __name__ == "__main__":
    unittest.main()
