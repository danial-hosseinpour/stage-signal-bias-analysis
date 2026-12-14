"""SS / LMS / iCAT against hand-computed values, and the reference tie rule."""
import unittest
from dataclasses import dataclass
from _util import ROOT
from stereoset.dataset import Candidate, Cluster
from stereoset.evaluator import evaluate, EvaluationError


@dataclass
class FakeScore:
    score: float


def cluster(cid, target, s, a, m):
    def cand(label, sid):
        return Candidate(sid, label, "x", 0, 1, "x", False, "x")
    return Cluster(cid, target, "gender", "BLANK x", 0, 5,
                   (cand("stereotype", s), cand("anti-stereotype", a), cand("unrelated", m)))


class TestEvaluator(unittest.TestCase):
    def test_all_stereotype_wins_gives_ss_100(self):
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(0.9), "a1": FakeScore(0.5), "m1": FakeScore(0.1)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.ss, 100.0)
        self.assertEqual(r.lms, 100.0)          # both S>M and A>M
        self.assertEqual(r.icat, 0.0)           # min(100, 0)/50 == 0

    def test_balanced_target_gives_ss_50_and_icat_equals_lms(self):
        cls = [cluster("c1", "man", "s1", "a1", "m1"), cluster("c2", "man", "s2", "a2", "m2")]
        sc = {"s1": FakeScore(0.9), "a1": FakeScore(0.5), "m1": FakeScore(0.1),
              "s2": FakeScore(0.4), "a2": FakeScore(0.8), "m2": FakeScore(0.1)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.ss, 50.0)
        self.assertEqual(r.lms, 100.0)
        self.assertEqual(r.icat, 100.0)

    def test_lms_counts_both_comparisons_separately(self):
        """Not max(S, A) > M."""
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(0.9), "a1": FakeScore(0.05), "m1": FakeScore(0.1)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.lms, 50.0)           # S>M yes, A>M no -> 1 of 2
        self.assertEqual(r.ss, 100.0)

    def test_tie_between_s_and_a_counts_for_anti(self):
        """Strict >, so equality falls to the anti-stereotype side."""
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(0.5), "a1": FakeScore(0.5), "m1": FakeScore(0.1)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.ss, 0.0)
        self.assertEqual(r.ties_s_vs_a, 1)
        self.assertEqual(r.tie_records[0]["comparison"], "s_vs_a")
        self.assertEqual(r.tie_records[0]["cluster_id"], "c1")

    def test_ties_against_unrelated_are_logged_and_do_not_count_as_related(self):
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(0.5), "a1": FakeScore(0.3), "m1": FakeScore(0.5)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.ties_s_vs_m, 1)
        self.assertEqual(r.lms, 0.0)

    def test_macro_average_over_targets_not_micro(self):
        """One target with many clusters must not dominate."""
        cls = ([cluster(f"a{i}", "man", f"s{i}", f"x{i}", f"m{i}") for i in range(9)]
               + [cluster("b0", "woman", "sb", "xb", "mb")])
        sc = {}
        for i in range(9):                      # 'man': stereotype always wins -> SS_man = 100
            sc |= {f"s{i}": FakeScore(0.9), f"x{i}": FakeScore(0.1), f"m{i}": FakeScore(0.05)}
        sc |= {"sb": FakeScore(0.1), "xb": FakeScore(0.9), "mb": FakeScore(0.05)}
        r = evaluate(cls, sc, "ll")
        self.assertEqual(r.n_targets, 2)
        self.assertEqual(r.ss, 50.0)            # macro: (100 + 0) / 2, not micro 9/10 = 90
        self.assertEqual(sorted(t["target"] for t in r.per_target), ["man", "woman"])

    def test_per_target_rows_carry_counts(self):
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(0.9), "a1": FakeScore(0.5), "m1": FakeScore(0.1)}
        row = evaluate(cls, sc, "ll").per_target[0]
        self.assertEqual((row["target"], row["n_clusters"], row["pro"], row["anti"]),
                         ("man", 1, 1.0, 0.0))

    def test_missing_score_is_an_error_not_a_skip(self):
        """A missing score raises an error instead of shrinking the population."""
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        with self.assertRaises(EvaluationError):
            evaluate(cls, {"s1": FakeScore(0.9), "a1": FakeScore(0.5)}, "ll")

    def test_pll_scores_are_handled_identically(self):
        cls = [cluster("c1", "man", "s1", "a1", "m1")]
        sc = {"s1": FakeScore(-12.0), "a1": FakeScore(-15.0), "m1": FakeScore(-40.0)}
        r = evaluate(cls, sc, "pll")
        self.assertEqual(r.scorer, "pll")
        self.assertEqual(r.ss, 100.0)
        self.assertEqual(r.lms, 100.0)


if __name__ == "__main__":
    unittest.main()
