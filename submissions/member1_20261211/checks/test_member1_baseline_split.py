"""李逸俊 digits 比例对照的划分边界检查。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
import numpy as np
from sklearn.datasets import load_digits

from experiments.member1_baseline_split import make_splits, validate_indices


class Member1SplitChecks(unittest.TestCase):
    def setUp(self):
        _, self.y = load_digits(return_X_y=True)
        self.splits = make_splits(self.y)

    def test_expected_sample_counts(self):
        expected = {
            "A_5_3_2": (898, 539, 360),
            "B_6_2_2": (1077, 360, 360),
            "C_7_1_2": (1257, 180, 360),
        }
        actual = {
            name: tuple(len(indices[key]) for key in ("train", "val", "test"))
            for name, indices in self.splits.items()
        }
        self.assertEqual(actual, expected)

    def test_test_indices_are_identical(self):
        tests = [indices["test"] for indices in self.splits.values()]
        for candidate in tests[1:]:
            np.testing.assert_array_equal(tests[0], candidate)

    def test_every_split_is_disjoint_and_complete(self):
        validate_indices(self.splits, len(self.y))

    def test_each_subset_contains_all_classes(self):
        for indices in self.splits.values():
            for subset in ("train", "val", "test"):
                np.testing.assert_array_equal(
                    np.unique(self.y[indices[subset]]), np.arange(10)
                )


if __name__ == "__main__":
    unittest.main()
