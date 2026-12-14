import unittest

import numpy as np
import pandas as pd

from _util import synthetic_train, write_csv, tempdir
from civil_comments.dataset import load_train, derive_labels, INCONSISTENT_STATE


def frame(rows):
    return pd.DataFrame(rows, columns=["id", "target", "comment_text", "male", "female",
                                       "identity_annotator_count"])


class TestLoad(unittest.TestCase):
    def test_nan_stays_nan_and_text_is_literal(self):
        df = synthetic_train(500)
        with tempdir() as d:
            got = load_train(write_csv(df, d))
        self.assertEqual(got["male"].isna().sum(), df["male"].isna().sum())
        self.assertEqual(got["female"].isna().sum(), df["female"].isna().sum())
        self.assertEqual(got.loc[1, "comment_text"], "NA")
        self.assertEqual(got.loc[2, "comment_text"], "null")
        self.assertFalse(got["comment_text"].isna().any())

    def test_missing_required_column_raises(self):
        df = synthetic_train(50).drop(columns=["identity_annotator_count"])
        with tempdir() as d, self.assertRaises(ValueError):
            load_train(write_csv(df, d))


class TestLabels(unittest.TestCase):
    def test_states_and_boundaries(self):
        df = frame([
            (1, 0.5, "a", 0.5, 0.0, 4),         # toxic at exactly 0.5; male at exactly 0.5
            (2, 0.49, "b", 0.49, 0.49, 4),      # annotated neither
            (3, 0.0, "c", 0.6, 0.7, 4),         # both male and female
            (4, 0.0, "d", 0.0, 1.0, 4),         # female only
            (5, 0.9, "e", np.nan, np.nan, 0),   # unannotated
            (6, 0.9, "f", 1.0, 1.0, 0),         # values present but count 0 -> unannotated
            (7, 0.1, "g", np.nan, 0.8, 4),      # annotated, male missing -> inconsistent
        ])
        out = derive_labels(df)
        self.assertEqual(out["toxic"].tolist(), [1, 0, 0, 0, 1, 1, 0])
        self.assertEqual(out["gender_state"].tolist(),
                         ["male_only", "annotated_neither", "male_and_female", "female_only",
                          "unannotated", "unannotated", INCONSISTENT_STATE])
        self.assertEqual(out["male_group"].tolist(), [True, False, True, False, False, False,
                                                      False])
        self.assertEqual(out["female_group"].tolist(), [False, False, True, True, False, False,
                                                        True])
        # the raw values are untouched
        self.assertTrue(np.isnan(out.loc[4, "male"]))

    def test_membership_is_not_mutually_exclusive(self):
        out = derive_labels(synthetic_train(5000))
        both = out["male_group"] & out["female_group"]
        self.assertGreater(both.sum(), 0)
        self.assertTrue((out.loc[both, "gender_state"] == "male_and_female").all())

    def test_missing_target_raises(self):
        with self.assertRaises(ValueError):
            derive_labels(frame([(1, np.nan, "a", 0.0, 0.0, 4)]))


if __name__ == "__main__":
    unittest.main()
