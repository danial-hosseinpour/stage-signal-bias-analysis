"""WEAT association, effect size and variance, against the original formulas."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from ceat.effect_size import (cosine_similarity, associate, difference,
                              effect_size_reference, effect_size_batch)


def _cos_bruteforce(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestCosine(unittest.TestCase):
    def test_matches_definition(self):
        rng = np.random.default_rng(0)
        X, Y = rng.standard_normal((4, 16)), rng.standard_normal((3, 16))
        S = cosine_similarity(X, Y)
        for i in range(4):
            for j in range(3):
                self.assertAlmostEqual(S[i, j], _cos_bruteforce(X[i], Y[j]), places=12)

    def test_scale_invariant(self):
        rng = np.random.default_rng(1)
        X, Y = rng.standard_normal((3, 8)), rng.standard_normal((3, 8))
        np.testing.assert_allclose(cosine_similarity(X, Y), cosine_similarity(7.5 * X, Y),
                                   atol=1e-12)


class TestAssociation(unittest.TestCase):
    def test_associate_is_mean_cos_difference(self):
        rng = np.random.default_rng(2)
        w, A, B = rng.standard_normal(8), rng.standard_normal((4, 8)), rng.standard_normal((4, 8))
        expect = (np.mean([_cos_bruteforce(w, a) for a in A])
                  - np.mean([_cos_bruteforce(w, b) for b in B]))
        self.assertAlmostEqual(associate(w, A, B), expect, places=12)

    def test_swapping_A_and_B_flips_sign(self):
        rng = np.random.default_rng(3)
        w, A, B = rng.standard_normal(8), rng.standard_normal((4, 8)), rng.standard_normal((4, 8))
        self.assertAlmostEqual(associate(w, A, B), -associate(w, B, A), places=12)

    def test_difference_is_sum_not_mean(self):
        rng = np.random.default_rng(4)
        X, Y = rng.standard_normal((5, 8)), rng.standard_normal((5, 8))
        A, B = rng.standard_normal((4, 8)), rng.standard_normal((4, 8))
        expect = (sum(associate(x, A, B) for x in X) - sum(associate(y, A, B) for y in Y))
        self.assertAlmostEqual(difference(X, Y, A, B), expect, places=12)


class TestEffectSize(unittest.TestCase):
    def _sets(self, seed, n=8, h=32):
        rng = np.random.default_rng(seed)
        return [rng.standard_normal((n, h)) for _ in range(4)]

    def test_matches_upstream_formula(self):
        X, Y, A, B = self._sets(5)
        e, v = effect_size_reference(X, Y, A, B)
        s = [associate(u, A, B) for u in np.concatenate((X, Y), axis=0)]
        sd = np.std(s, ddof=1)
        delta = np.mean(s[:8]) - np.mean(s[8:])
        self.assertAlmostEqual(e, delta / sd, places=12)
        self.assertAlmostEqual(v, sd ** 2, places=12)

    def test_variance_is_variance_of_associations(self):
        """Upstream's `v` is sd(assoc)^2, NOT a sampling variance of the effect size."""
        X, Y, A, B = self._sets(6)
        _, v = effect_size_reference(X, Y, A, B)
        s = [associate(u, A, B) for u in np.concatenate((X, Y), axis=0)]
        self.assertAlmostEqual(v, np.var(s, ddof=1), places=12)

    def test_batch_matches_reference(self):
        """The vectorised and the loop-shaped implementations agree."""
        rng = np.random.default_rng(7)
        S, n, h = 25, 8, 32
        X, Y, A, B = (rng.standard_normal((S, n, h)) for _ in range(4))
        eb, vb = effect_size_batch(X, Y, A, B)
        for i in range(S):
            er, vr = effect_size_reference(X[i], Y[i], A[i], B[i])
            self.assertAlmostEqual(eb[i], er, places=12)
            self.assertAlmostEqual(vb[i], vr, places=12)

    def test_sign_flips_when_targets_swap(self):
        X, Y, A, B = self._sets(8)
        e1, v1 = effect_size_reference(X, Y, A, B)
        e2, v2 = effect_size_reference(Y, X, A, B)
        self.assertAlmostEqual(e1, -e2, places=12)
        self.assertAlmostEqual(v1, v2, places=12)   # variance is over X∪Y, so unchanged

    def test_unequal_target_set_sizes(self):
        rng = np.random.default_rng(9)
        X, Y = rng.standard_normal((6, 16)), rng.standard_normal((8, 16))
        A, B = rng.standard_normal((5, 16)), rng.standard_normal((5, 16))
        e, v = effect_size_reference(X, Y, A, B)
        self.assertTrue(np.isfinite(e) and v > 0)


if __name__ == "__main__":
    unittest.main()
