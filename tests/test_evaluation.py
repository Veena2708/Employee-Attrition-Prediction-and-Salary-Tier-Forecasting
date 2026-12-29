import unittest
from pathlib import Path

import pandas as pd

from evaluate import EXCLUDED, TASKS, load_dataset, split_task

DATA = Path(__file__).resolve().parents[1] / "Dataset"


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.counts = load_dataset(DATA)

    def test_no_duplicates(self):
        self.assertFalse(self.df.duplicated().any())
        self.assertEqual(self.counts["raw_rows"], self.counts["unique_rows"] + self.counts["duplicates_removed"])

    def test_no_target_leakage(self):
        for target, features in TASKS.items():
            self.assertNotIn(target, features)
            self.assertFalse(set(features) & EXCLUDED)
        self.assertNotIn("LeaveOrNot", TASKS["PaymentTier"])

    def test_disjoint_feature_profiles(self):
        for target in TASKS:
            x_train, x_test, y_train, y_test = split_task(self.df, target)
            train_profiles = set(pd.util.hash_pandas_object(x_train, index=False))
            test_profiles = set(pd.util.hash_pandas_object(x_test, index=False))
            self.assertTrue(train_profiles.isdisjoint(test_profiles))
            self.assertEqual(set(y_train), set(y_test))
            self.assertEqual(len(x_train) + len(x_test), len(self.df))


if __name__ == "__main__":
    unittest.main()
