"""Run regression tests and audit saved final results without training new candidates."""
import argparse
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
from config import ROOT
from data import read_idx
from utils import read_json, save_json, file_digest, json_digest


def audit(base):
    checks = []
    _, yd = load_digits(return_X_y=True)
    yf = read_idx(ROOT / "datasets/fashion/train-labels-idx1-ubyte.gz")
    yft = read_idx(ROOT / "datasets/fashion/t10k-labels-idx1-ubyte.gz")
    for task in (1, 2, 3):
        out = base / f"task{task}"
        with np.load(out / "indices.npz", allow_pickle=False) as z:
            ids = {key: z[key] for key in z.files}
        assert np.intersect1d(ids["train"], ids["val"]).size == 0
        source = yf if task == 3 else yd
        for path in out.glob("*_validation/predictions.csv"):
            p = pd.read_csv(path)
            np.testing.assert_array_equal(p.dataset_index, ids["val"])
            np.testing.assert_array_equal(p.true, source[ids["val"]])
            cm = np.loadtxt(path.parent / "confusion_counts.csv", delimiter=",")
            np.testing.assert_array_equal(cm, confusion_matrix(p.true, p.predicted, labels=np.arange(10)))
        checks.append(f"Task {task}: validation sample identity and confusion matrices")
        if task == 1:
            continue
        selected = read_json(out / "selected_config.json")
        refit = read_json(out / "refit_manifest.json")
        test = read_json(out / "test_manifest.json")
        assert json_digest(selected) == refit["selection_digest"]
        assert json_digest(refit) == test["refit_manifest_digest"]
        assert refit["n_train"] == len(ids["train"]) + len(ids["val"])
        for m in refit["models"]:
            assert file_digest(out / m["file"]) == m["sha256"]
        metrics = pd.read_csv(out / "test_results.csv")
        for path in out.glob("*_test/predictions.csv"):
            model = path.parent.name.removesuffix("_test")
            pred = pd.read_csv(path)
            np.testing.assert_array_equal(pred.dataset_index, ids["test"])
            np.testing.assert_array_equal(pred.true, (yft if task == 3 else yd)[ids["test"]])
            row = metrics[metrics.model == model].iloc[0]
            assert abs(accuracy_score(pred.true, pred.predicted) - row.accuracy) < 1e-12
            assert abs(f1_score(pred.true, pred.predicted, average="macro") - row.macro_f1) < 1e-12
        strategies = pd.read_csv(out / "strategy_comparison.csv")
        rbf = strategies[strategies.group == "strategy"]
        gammas = [__import__("json").loads(p).get("gamma") for p in rbf.parameters]
        assert len(set(gammas)) == 1
        checks.append(f"Task {task}: immutable selection, model hashes, refit size, test metrics, fixed gamma")
        if task == 3:
            changes = pd.read_csv(out / "confusion_pair_comparison.csv")
            expected = read_json(out / "fixed_confusion_pairs.json")["pairs"]
            for _, group in changes.groupby("model"):
                assert group[["class_a_id", "class_b_id"]].values.tolist() == expected
            checks.append("Fashion: same two validation-selected target pairs across strategies")
    ratio_plan = read_json(base / "ratios/plan.json")
    grouped = {}
    for record in ratio_plan["models"]:
        with np.load(base / "ratios" / record["tag"] / "indices.npz", allow_pickle=False) as z:
            ids = {k: z[k] for k in z.files}
        key = record["task"]
        dev = np.sort(np.r_[ids["train"], ids["val"]])
        if key in grouped:
            np.testing.assert_array_equal(grouped[key][0], dev)
            np.testing.assert_array_equal(grouped[key][1], ids["test"])
        else:
            grouped[key] = (dev, ids["test"])
        assert file_digest(base / "ratios" / record["tag"] / "trained_subset.joblib") == record["model_sha256"]
        with np.load(base / "ratios" / record["tag"] / "test_predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["dataset_index"], ids["test"])
            np.testing.assert_array_equal(z["y_true"], (yft if key == 3 else yd)[ids["test"]])
    checks.append("Both ratio experiments: identical development pools/test identities; subset models unchanged")
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/final")
    p.add_argument("--unit-only", action="store_true")
    args = p.parse_args()
    temporary = (ROOT / "tmp/checks").resolve()
    assert temporary.is_relative_to(ROOT.resolve())
    temporary.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(temporary)
    with threadpool_limits(2):
        suite = unittest.defaultTestLoader.discover(str(ROOT / "checks"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
        checks = [] if args.unit_only else audit(args.output.resolve())
    if not args.unit_only:
        save_json(args.output / "verification.json", {"unit_tests": result.testsRun,
                  "failures": 0, "audit_checks": checks, "formal_test_data_used_for_model_selection": False})
    for c in checks:
        print("PASS", c)


if __name__ == "__main__":
    main()
