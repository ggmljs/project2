"""李逸俊 Fashion-MNIST 比例对照的划分检查（不训练模型）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
import numpy as np

from experiments.member1_fashion_split import (
    make_comparison_splits,
    validate_comparison_splits,
    validate_source_indices,
)


class Member1FashionSplitChecks(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(10), 6000)
        self.y_test = np.repeat(np.arange(10), 1000)
        train = np.concatenate([np.arange(k * 6000, k * 6000 + 800) for k in range(10)])
        val = np.concatenate([np.arange(k * 6000 + 800, k * 6000 + 1000) for k in range(10)])
        test = np.concatenate([np.arange(k * 1000, k * 1000 + 200) for k in range(10)])
        self.source = {
            "dev": np.concatenate([train, val]),
            "train": train,
            "val": val,
            "test": test,
        }

    def test_source_indices_are_valid(self):
        validate_source_indices(self.source, self.y, self.y_test)

    def test_expected_comparison_counts(self):
        splits = make_comparison_splits(self.source, self.y)
        actual = {
            name: tuple(len(indices[key]) for key in ("train", "val", "test"))
            for name, indices in splits.items()
        }
        self.assertEqual(actual, {
            "A_6000_4000": (6000, 4000, 2000),
            "B_7000_3000": (7000, 3000, 2000),
            "C_8000_2000": (8000, 2000, 2000),
        })

    def test_fixed_test_and_complete_development_pool(self):
        splits = make_comparison_splits(self.source, self.y)
        validate_comparison_splits(splits, self.source)

    def test_main_8000_2000_split_is_preserved(self):
        splits = make_comparison_splits(self.source, self.y)
        np.testing.assert_array_equal(splits["C_8000_2000"]["train"], self.source["train"])
        np.testing.assert_array_equal(splits["C_8000_2000"]["val"], self.source["val"])


if __name__ == "__main__":
    unittest.main()
