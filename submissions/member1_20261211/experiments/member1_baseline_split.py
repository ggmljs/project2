"""李逸俊：digits 线性基线与训练/验证比例对照（验证阶段）。

本入口固定同一批 20% 测试样本，只改变剩余 80% 开发样本中的
训练/验证分配。当前阶段不预测测试集；全组方案锁定后再补最终测试指标。

运行：
    python experiments/member1_baseline_split.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import save_indices  # noqa: E402
from utils import fingerprint, save_json, save_table  # noqa: E402
from visualize import data_summary, write_evaluation  # noqa: E402


SEED = 42
MODEL_PARAMETERS = {"kernel": "linear", "C": 1}
SPLITS = {
    "A_5_3_2": {"nominal_ratio": "5:3:2", "validation_ratio_in_dev": 3 / 8},
    "B_6_2_2": {"nominal_ratio": "6:2:2", "validation_ratio_in_dev": 1 / 4},
    "C_7_1_2": {"nominal_ratio": "7:1:2", "validation_ratio_in_dev": 1 / 8},
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "member1" / "digits_split_comparison",
        help="本实验结果目录",
    )
    parser.add_argument(
        "--shared-indices",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "digits_indices.npz",
        help="供 Task 2 复用的 6:2:2 索引文件",
    )
    return parser.parse_args(argv)


def class_counts(y, indices):
    counts = np.bincount(y[indices], minlength=10)
    return {str(label): int(count) for label, count in enumerate(counts)}


def make_splits(y):
    all_indices = np.arange(len(y))
    development, test = train_test_split(
        all_indices,
        test_size=0.20,
        stratify=y,
        random_state=SEED,
    )
    result = {}
    for split_id, settings in SPLITS.items():
        train, validation = train_test_split(
            development,
            test_size=settings["validation_ratio_in_dev"],
            stratify=y[development],
            random_state=SEED,
        )
        result[split_id] = {"train": train, "val": validation, "test": test.copy()}
    return result


def save_class_count_table(path, y, split_indices):
    rows = []
    for split_id, indices in split_indices.items():
        for subset in ("train", "val", "test"):
            counts = class_counts(y, indices[subset])
            for label, count in counts.items():
                rows.append({
                    "split_id": split_id,
                    "nominal_ratio": SPLITS[split_id]["nominal_ratio"],
                    "subset": "validation" if subset == "val" else subset,
                    "class": int(label),
                    "count": count,
                })
    save_table(path, rows)


def plot_comparisons(output, rows):
    ordered = sorted(rows, key=lambda row: row["n_train"])
    x = [row["n_train"] for row in ordered]
    labels = [row["nominal_ratio"] for row in ordered]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, [row["train_accuracy"] for row in ordered], "o-", label="Train accuracy")
    ax.plot(x, [row["validation_accuracy"] for row in ordered], "s-", label="Validation accuracy")
    for sample_count, score, label in zip(
        x, [row["validation_accuracy"] for row in ordered], labels
    ):
        ax.annotate(label, (sample_count, score), xytext=(0, -16),
                    textcoords="offset points", ha="center")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Accuracy")
    ax.set_title("Digits split ratio: sample size vs accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "sample_size_vs_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, [row["fit_seconds"] for row in ordered], "o-", color="tab:orange")
    for sample_count, seconds, label in zip(
        x, [row["fit_seconds"] for row in ordered], labels
    ):
        ax.annotate(label, (sample_count, seconds), xytext=(0, 8),
                    textcoords="offset points", ha="center")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Fit time (seconds)")
    ax.set_title("Digits split ratio: sample size vs fit time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "sample_size_vs_fit_time.png", dpi=160)
    plt.close(fig)


def validate_indices(split_indices, n_samples):
    expected_test = None
    expected_all = set(range(n_samples))
    for split_id, indices in split_indices.items():
        train, val, test = (indices[key] for key in ("train", "val", "test"))
        if len(set(train) & set(val)) or len(set(train) & set(test)) or len(set(val) & set(test)):
            raise AssertionError(f"{split_id} 的训练/验证/测试索引发生重叠")
        if set(np.concatenate([train, val, test])) != expected_all:
            raise AssertionError(f"{split_id} 未完整覆盖 digits 数据")
        if expected_test is None:
            expected_test = test
        elif not np.array_equal(expected_test, test):
            raise AssertionError("三种比例没有复用同一批测试样本")


def run(output, shared_indices):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    (output / "indices").mkdir(exist_ok=True)

    X, y = load_digits(return_X_y=True)
    split_indices = make_splits(y)
    validate_indices(split_indices, len(y))

    rows = []
    predictions = {}
    for split_id, indices in split_indices.items():
        index_path = output / "indices" / f"{split_id}.npz"
        save_indices(index_path, **indices)

        model = SVC(**MODEL_PARAMETERS)
        started = perf_counter()
        model.fit(X[indices["train"]], y[indices["train"]])
        fit_seconds = perf_counter() - started

        train_prediction = model.predict(X[indices["train"]])
        validation_prediction = model.predict(X[indices["val"]])
        predictions[split_id] = validation_prediction
        train_accuracy = accuracy_score(y[indices["train"]], train_prediction)
        validation_accuracy = accuracy_score(y[indices["val"]], validation_prediction)

        model_path = output / "models" / f"{split_id}_linear_C1.joblib"
        joblib.dump(model, model_path)
        rows.append({
            "dataset": "digits",
            "split_id": split_id,
            "nominal_ratio": SPLITS[split_id]["nominal_ratio"],
            "seed": SEED,
            "n_train": len(indices["train"]),
            "n_validation": len(indices["val"]),
            "n_test": len(indices["test"]),
            "train_class_counts": json.dumps(class_counts(y, indices["train"]), sort_keys=True),
            "validation_class_counts": json.dumps(class_counts(y, indices["val"]), sort_keys=True),
            "test_class_counts": json.dumps(class_counts(y, indices["test"]), sort_keys=True),
            "feature": "raw_pixels_64d",
            "kernel": "linear",
            "C": 1,
            "dimensions": 64,
            "train_accuracy": train_accuracy,
            "validation_accuracy": validation_accuracy,
            "validation_macro_f1": f1_score(
                y[indices["val"]], validation_prediction, average="macro", zero_division=0
            ),
            "train_validation_accuracy_gap": train_accuracy - validation_accuracy,
            "fit_seconds": fit_seconds,
            "test_accuracy": None,
            "test_macro_f1": None,
            "test_status": "pending_group_plan_lock",
            "indices_file": index_path.relative_to(output).as_posix(),
            "model_file": model_path.relative_to(output).as_posix(),
        })

    main_indices = split_indices["B_6_2_2"]
    save_indices(shared_indices.resolve(), **main_indices)
    save_indices(output / "shared_digits_6_2_2_indices.npz", **main_indices)

    save_table(output / "digits_split_comparison_validation.csv", rows)
    save_class_count_table(output / "digits_split_class_counts.csv", y, split_indices)
    plot_comparisons(output, rows)

    # 主实验 6:2:2 的完整 Task 1 验收材料。
    train = (X[main_indices["train"]], y[main_indices["train"]])
    validation = (X[main_indices["val"]], y[main_indices["val"]])
    test = (X[main_indices["test"]], y[main_indices["test"]])
    baseline_output = output / "task1_baseline_6_2_2"
    baseline_output.mkdir(exist_ok=True)
    data_summary(baseline_output, [train, validation, test], list(map(str, range(10))))
    write_evaluation(
        baseline_output,
        "D0_validation",
        predictions["B_6_2_2"],
        *validation,
        list(map(str, range(10))),
        5,
    )

    save_json(output / "experiment_conditions.json", {
        "stage": "validation_only",
        "dataset": "sklearn.datasets.load_digits",
        "n_total": len(y),
        "seed": SEED,
        "model": MODEL_PARAMETERS,
        "feature": "raw 8x8 pixels flattened to 64 dimensions",
        "standardization": False,
        "pca": False,
        "fixed_test_samples": len(main_indices["test"]),
        "test_evaluated": False,
        "data_fingerprint": fingerprint(X, y),
        "shared_6_2_2_indices": str(shared_indices.resolve()),
        "timing": "wall time for model.fit only; excludes prediction, I/O and plotting",
    })
    save_json(output / "environment.json", {
        "time": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": SEED,
        "libraries": {
            package: version(package)
            for package in ["numpy", "pandas", "scikit-learn", "matplotlib", "joblib"]
        },
        "timing": "wall time for model.fit only; excludes prediction, I/O and plotting",
    })
    print(f"Member 1 digits validation complete: {output}")
    print("Test set was not predicted or evaluated.")


def main(argv=None):
    args = parse_args(argv)
    run(args.output, args.shared_indices)


if __name__ == "__main__":
    main()
