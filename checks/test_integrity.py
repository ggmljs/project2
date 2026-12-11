"""Regression checks for the actual integration failures and feature persistence."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
import joblib
import numpy as np
from sklearn.datasets import load_digits
from model import build_pipeline
from features import FashionFeatures
from config import get_task_config
from data import load_dataset


class IntegrationChecks(unittest.TestCase):
    def test_shape_feature_keeps_image_identity_and_dimension(self):
        # Row order is critical for the previously broken handoff.
        rng = np.random.default_rng(42)
        images = rng.random((3, 28, 28))
        for kind, dimensions in [("hog_shape", 1429), ("hog_multiscale", 1620),
                                  ("hog_multiscale_shape", 1753)]:
            f = FashionFeatures(kind=kind)
            original = f.fit_transform(images)
            self.assertEqual(original.shape, (3, dimensions))
            np.testing.assert_allclose(f.transform(images[[2, 0, 1]]), original[[2, 0, 1]])
            self.assertTrue(np.isfinite(original).all())

    def test_digit_feature_model_roundtrip_and_gamma_stays_numeric(self):
        X, y = load_digits(return_X_y=True)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ["blocks", "profiles", "center", "deskew_half"]:
                pipeline = build_pipeline({"kernel": "rbf", "C": 1, "gamma": .001,
                                           "digit_feature": kind}, {"dataset": "digits"})
                pipeline.fit(X[:120], y[:120])
                path = Path(folder) / f"{kind}.joblib"
                joblib.dump(pipeline, path)
                restored = joblib.load(path)
                np.testing.assert_array_equal(pipeline.predict(X[120:140]), restored.predict(X[120:140]))
                self.assertEqual(restored.steps[-1][1]._gamma, .001)

    def test_augmentation_occurs_in_fit_only(self):
        X, y = load_digits(return_X_y=True)
        pipeline = build_pipeline({"kernel": "rbf", "C": 1, "gamma": .001, "augment": True},
                                  {"dataset": "digits"})
        pipeline.fit(X[:50], y[:50])
        self.assertEqual(pipeline.steps[-1][1].shape_fit_[0], 250)
        self.assertEqual(len(pipeline.predict(X[50:70])), 20)

    def test_fashion_export_and_loaded_order_are_identical(self):
        directory = Path(__file__).resolve().parents[1] / "datasets/fashion"
        if not (directory / "train-images-idx3-ubyte.gz").exists():
            self.skipTest("official local data absent")
        with tempfile.TemporaryDirectory() as folder:
            cfg = get_task_config(3, output=Path(folder), data_dir=directory)
            dataset = load_dataset(cfg)
            from data import read_idx
            labels = read_idx(directory / "train-labels-idx1-ubyte.gz")
            with np.load(Path(folder) / "indices.npz", allow_pickle=False) as ids:
                np.testing.assert_array_equal(dataset.validation[1], labels[ids["val"]])
                self.assertEqual(np.intersect1d(ids["train"], ids["val"]).size, 0)


if __name__ == "__main__":
    unittest.main()
