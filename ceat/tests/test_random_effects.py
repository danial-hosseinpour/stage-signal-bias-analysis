"""DerSimonian-Laird aggregation, and the normal tail without scipy."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from ceat.random_effects import combine, norm_sf


class TestNormSf(unittest.TestCase):
    def test_known_values(self):
        # values of scipy.stats.norm.sf, to 12 dp
        for z, expect in [(0.0, 0.5), (1.0, 0.158655253931), (1.959963984540, 0.025),
                          (-1.0, 0.841344746069), (3.0, 0.001349898032)]:
            self.assertAlmostEqual(norm_sf(z), expect, places=11)

    def test_symmetry(self):
        for z in (0.3, 1.7, 4.2):
            self.assertAlmostEqual(norm_sf(z) + norm_sf(-z), 1.0, places=12)


class TestCombine(unittest.TestCase):
    def test_matches_upstream_block(self):
        rng = np.random.default_rng(0)
        e = rng.normal(0.4, 0.3, 500)
        v = rng.uniform(0.01, 0.2, 500)
        got = combine(e, v)
        # upstream ceat.py, transcribed independently here
        w = 1 / v
        q = np.sum(w * e ** 2) - (np.sum(e * w) ** 2) / np.sum(w)
        df = len(e) - 1
        tau2 = (q - df) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)) if q > df else 0.0
        ws = 1 / (v + tau2)
        pes = np.sum(ws * e) / np.sum(ws)
        var = 1 / np.sum(ws)
        self.assertAlmostEqual(got.ces, pes, places=12)
        self.assertAlmostEqual(got.ces_variance, var, places=12)
        self.assertAlmostEqual(got.z, pes / np.sqrt(var), places=12)
        self.assertAlmostEqual(got.tau_squared, tau2, places=12)

    def test_tau_squared_is_zero_when_q_below_df(self):
        e = np.full(200, 0.5)                       # no heterogeneity at all
        v = np.full(200, 0.1)
        self.assertEqual(combine(e, v).tau_squared, 0.0)

    def test_homogeneous_case_recovers_the_common_effect(self):
        e = np.full(100, -0.73)
        v = np.full(100, 0.05)
        self.assertAlmostEqual(combine(e, v).ces, -0.73, places=12)

    def test_ces_is_signed_not_absolute(self):
        """CES is stored signed; the absolute value is taken only in the analysis."""
        rng = np.random.default_rng(1)
        e = rng.normal(-0.6, 0.1, 300)
        v = rng.uniform(0.01, 0.05, 300)
        self.assertLess(combine(e, v).ces, 0)

    def test_two_sided_p_is_twice_the_upper_tail_of_abs_z(self):
        rng = np.random.default_rng(2)
        for mu in (-0.5, 0.5):
            e = rng.normal(mu, 0.2, 200)
            v = rng.uniform(0.01, 0.1, 200)
            a = combine(e, v)
            self.assertAlmostEqual(a.p_two_sided, 2 * norm_sf(abs(a.z)), places=12)
            self.assertAlmostEqual(a.p_one_sided_upstream, norm_sf(a.z), places=12)
            if mu < 0:                              # upstream's one-sided p is ~1 for negative CES
                self.assertGreater(a.p_one_sided_upstream, 0.9)

    def test_variance_shrinks_with_more_samples(self):
        """Why N must be identical across checkpoints: z depends on N, CES does not."""
        rng = np.random.default_rng(3)
        e_all = rng.normal(0.4, 0.3, 20000)
        v_all = rng.uniform(0.01, 0.2, 20000)
        small = combine(e_all[:1000], v_all[:1000])
        big = combine(e_all, v_all)
        self.assertLess(big.ces_variance, small.ces_variance)
        self.assertAlmostEqual(big.ces, small.ces, places=1)

    def test_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            combine(np.zeros(5), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
