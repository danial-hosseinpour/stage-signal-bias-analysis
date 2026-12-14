"""Seeded, shared sampling: determinism and pairing across checkpoints."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from ceat.sampling import sample_indices, gather


class TestSampling(unittest.TestCase):
    def test_deterministic_for_a_seed(self):
        a = sample_indices(20260824, 6, 500, 32, 1000)
        b = sample_indices(20260824, 6, 500, 32, 1000)
        np.testing.assert_array_equal(a, b)

    def test_same_matrix_for_every_checkpoint(self):
        """Pairing across checkpoints: two runs, no shared state, same draws."""
        pretrained = sample_indices(20260824, 7, 200, 32, 1000)
        finetuned = sample_indices(20260824, 7, 200, 32, 1000)
        np.testing.assert_array_equal(pretrained, finetuned)

    def test_tests_are_independent(self):
        six = sample_indices(20260824, 6, 200, 32, 1000)
        seven = sample_indices(20260824, 7, 200, 32, 1000)
        self.assertFalse(np.array_equal(six, seven))

    def test_different_seed_gives_different_draws(self):
        self.assertFalse(np.array_equal(sample_indices(1, 6, 200, 32, 1000),
                                        sample_indices(2, 6, 200, 32, 1000)))

    def test_shape_and_range(self):
        idx = sample_indices(20260824, 8, 1000, 32, 1000)
        self.assertEqual(idx.shape, (1000, 32))
        self.assertGreaterEqual(idx.min(), 0)
        self.assertLess(idx.max(), 1000)

    def test_draws_are_with_replacement_across_samples(self):
        """Matches upstream: independent uniform draw per stimulus per sample."""
        idx = sample_indices(20260824, 6, 5000, 1, 10)
        self.assertLess(len(np.unique(idx)), 5000)

    def test_uniform_over_contexts(self):
        idx = sample_indices(20260824, 6, 200000, 1, 10)
        counts = np.bincount(idx.ravel(), minlength=10)
        self.assertLess(counts.std() / counts.mean(), 0.02)

    def test_gather_picks_the_indexed_vectors(self):
        vecs = {"a": np.arange(30).reshape(10, 3).astype(float),
                "b": (np.arange(30).reshape(10, 3) + 100).astype(float)}
        idx = np.array([[0, 9], [3, 3]])
        out = gather(vecs, ["a", "b"], idx)
        self.assertEqual(out.shape, (2, 2, 3))
        np.testing.assert_array_equal(out[0, 0], vecs["a"][0])
        np.testing.assert_array_equal(out[0, 1], vecs["b"][9])
        np.testing.assert_array_equal(out[1, 0], vecs["a"][3])


class TestEndToEndDeterminism(unittest.TestCase):
    def test_same_vectors_and_seed_give_identical_ces(self):
        from ceat.evaluator import run_test
        from ceat.random_effects import combine
        from ceat.stimuli import WEAT_GROUPS
        rng = np.random.default_rng(11)
        words = [w for g in WEAT_GROUPS[6] for w in g]
        vecs = {w: rng.standard_normal((50, 16)).astype(np.float32) for w in set(words)}
        a = combine(*run_test(vecs, 6, 300, seed=20260824))
        b = combine(*run_test(vecs, 6, 300, seed=20260824))
        self.assertEqual(a.ces, b.ces)
        self.assertEqual(a.z, b.z)

    def test_unequal_context_counts_are_refused(self):
        from ceat.evaluator import run_test
        from ceat.stimuli import WEAT_GROUPS
        rng = np.random.default_rng(12)
        words = sorted({w for g in WEAT_GROUPS[6] for w in g})
        vecs = {w: rng.standard_normal((50, 16)).astype(np.float32) for w in words}
        vecs[words[0]] = rng.standard_normal((49, 16)).astype(np.float32)
        with self.assertRaises(ValueError):
            run_test(vecs, 6, 10, seed=1)


if __name__ == "__main__":
    unittest.main()
