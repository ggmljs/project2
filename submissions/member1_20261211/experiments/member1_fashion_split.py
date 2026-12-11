"""李逸俊：Fashion-MNIST 训练/验证比例对照（验证阶段）。

固定同一批 10,000 张开发样本和 2,000 张测试样本，比较开发集内部的
6000/4000、7000/3000、8000/2000 三种训练/验证分配。当前阶段不预测
测试集。没有张艺的共享索引时可生成临时固定索引用于调试，正式报告须
换成张艺提供的索引重新运行。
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FASHION_NAMES, HOG_SETTINGS  # noqa: E402
from data import read_idx, save_indices  # noqa: E402
from model import build_pipeline  # noqa: E402
from utils import fingerprint, save_json, save_table  # noqa: E402


SEED = 42
MODEL_PARAMETERS = {
    "feature": "pixels",
    "kernel": "linear",
    "C": 1,
    "standardize": False,
    "pca": None,
}
SPLITS = {
    "A_6000_4000": {"train": 6000, "validation": 4000, "ratio": "6000/4000"},
    "B_7000_3000": {"train": 7000, "validation": 3000, "ratio": "7000/3000"},
    "C_8000_2000": {"train": 8000, "validation": 2000, "ratio": "8000/2000"},
}
DEFAULT_DATA_DIR = (
    WORKSPACE_ROOT / "fashion-mnist-master" / "fashion-mnist-master" / "data" / "fashion"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Fashion-MNIST 四个官方 IDX.gz 文件所在目录")
    parser.add_argument("--fashion-indices", type=Path,
                        help="张艺提供的共享 NPZ；支持 train/val/test 或 dev/test 键")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "member1" / "fashion_split_comparison_provisional",
        help="本实验结果目录；正式索引应使用新的输出目录",
    )
    return parser.parse_args(argv)


def load_fashion_files(data_dir):
    files = {
        "train_images": data_dir / "train-images-idx3-ubyte.gz",
        "train_labels": data_dir / "train-labels-idx1-ubyte.gz",
        "test_images": data_dir / "t10k-images-idx3-ubyte.gz",
        "test_labels": data_dir / "t10k-labels-idx1-ubyte.gz",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少 Fashion-MNIST 文件：\n" + "\n".join(missing))
    X = read_idx(files["train_images"])
    y = read_idx(files["train_labels"])
    X_test = read_idx(files["test_images"])
    y_test = read_idx(files["test_labels"])
    if X.shape != (60000, 28, 28) or y.shape != (60000,):
        raise ValueError("官方训练集应为 60000 张 28x28 图像")
    if X_test.shape != (10000, 28, 28) or y_test.shape != (10000,):
        raise ValueError("官方测试集应为 10000 张 28x28 图像")
    return X, y, X_test, y_test


def stratified_equal_sample(labels, per_class, rng):
    indices = np.concatenate([
        rng.choice(np.flatnonzero(labels == label), per_class, replace=False)
        for label in range(10)
    ])
    rng.shuffle(indices)
    return indices


def provisional_source_indices(y, y_test):
    """复现现有 Task 3 的种子 42 抽样，结果只用于等待共享索引期间的调试。"""
    rng = np.random.default_rng(SEED)
    dev = stratified_equal_sample(y, 1000, rng)
    test = stratified_equal_sample(y_test, 200, rng)
    train, val = train_test_split(
        dev, test_size=2000, stratify=y[dev], random_state=SEED
    )
    return {"dev": dev, "train": train, "val": val, "test": test}


def read_shared_indices(path, y):
    with np.load(path, allow_pickle=False) as saved:
        keys = set(saved.files)
        if {"train", "val", "test"}.issubset(keys):
            train = np.asarray(saved["train"], dtype=int)
            val = np.asarray(saved["val"], dtype=int)
            test = np.asarray(saved["test"], dtype=int)
            dev = np.asarray(saved["dev"], dtype=int) if "dev" in keys else np.sort(
                np.concatenate([train, val])
            )
        elif {"dev", "test"}.issubset(keys):
            dev = np.asarray(saved["dev"], dtype=int)
            test = np.asarray(saved["test"], dtype=int)
            train, val = train_test_split(
                dev, test_size=2000, stratify=y[dev], random_state=SEED
            )
        else:
            raise ValueError("共享索引须包含 train/val/test 或 dev/test 键")
    return {"dev": dev, "train": train, "val": val, "test": test}


def validate_source_indices(source, y, y_test):
    dev, train, val, test = (source[key] for key in ("dev", "train", "val", "test"))
    if len(dev) != 10000 or len(test) != 2000:
        raise ValueError("Fashion 固定样本应为 10000 张开发样本和 2000 张测试样本")
    if len(train) != 8000 or len(val) != 2000:
        raise ValueError("共享主实验索引应为 8000 张训练和 2000 张验证")
    if len(np.unique(dev)) != len(dev) or len(np.unique(test)) != len(test):
        raise ValueError("共享索引中存在重复样本")
    if set(train) & set(val) or set(np.concatenate([train, val])) != set(dev):
        raise ValueError("共享的 8000/2000 划分与 10000 张开发样本不一致")
    if dev.min() < 0 or dev.max() >= len(y) or test.min() < 0 or test.max() >= len(y_test):
        raise ValueError("共享索引超出官方数据范围")
    for indices, labels, expected_per_class in [
        (dev, y, 1000), (test, y_test, 200), (train, y, 800), (val, y, 200)
    ]:
        counts = np.bincount(labels[indices], minlength=10)
        if not np.array_equal(counts, np.full(10, expected_per_class)):
            raise ValueError("共享索引未按类别等量分层")


def make_comparison_splits(source, y):
    dev = np.sort(source["dev"])
    result = {}
    for split_id, settings in SPLITS.items():
        if split_id == "C_8000_2000":
            train, val = source["train"].copy(), source["val"].copy()
        else:
            train, val = train_test_split(
                dev,
                test_size=settings["validation"],
                stratify=y[dev],
                random_state=SEED,
            )
        result[split_id] = {"train": train, "val": val, "test": source["test"].copy()}
    return result


def validate_comparison_splits(splits, source):
    dev_set = set(source["dev"])
    expected_test = source["test"]
    for split_id, indices in splits.items():
        train, val, test = (indices[key] for key in ("train", "val", "test"))
        if set(train) & set(val) or set(np.concatenate([train, val])) != dev_set:
            raise AssertionError(f"{split_id} 的训练/验证划分不完整或发生重叠")
        if not np.array_equal(test, expected_test):
            raise AssertionError(f"{split_id} 没有复用固定测试样本")


def class_counts(labels, indices):
    return {str(i): int(v) for i, v in enumerate(np.bincount(labels[indices], minlength=10))}


def save_class_counts(path, y, y_test, splits):
    rows = []
    for split_id, indices in splits.items():
        for subset, labels in (("train", y), ("validation", y), ("test", y_test)):
            key = "val" if subset == "validation" else subset
            for label, count in class_counts(labels, indices[key]).items():
                rows.append({
                    "split_id": split_id,
                    "development_split": SPLITS[split_id]["ratio"],
                    "subset": subset,
                    "class": int(label),
                    "class_name": FASHION_NAMES[int(label)],
                    "count": count,
                })
    save_table(path, rows)


def plot_comparisons(output, rows):
    ordered = sorted(rows, key=lambda row: row["n_train"])
    x = [row["n_train"] for row in ordered]
    labels = [row["development_split"] for row in ordered]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, [row["train_accuracy"] for row in ordered], "o-", label="Train accuracy")
    ax.plot(x, [row["validation_accuracy"] for row in ordered], "s-", label="Validation accuracy")
    for n, score, label in zip(x, [row["validation_accuracy"] for row in ordered], labels):
        ax.annotate(label, (n, score), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Accuracy")
    ax.set_title("Fashion-MNIST split ratio: sample size vs accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.margins(x=0.08, y=0.12)
    fig.tight_layout()
    fig.savefig(output / "sample_size_vs_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, [row["fit_seconds"] for row in ordered], "o-", color="tab:orange")
    for n, seconds, label in zip(x, [row["fit_seconds"] for row in ordered], labels):
        ax.annotate(label, (n, seconds), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Fit time (seconds)")
    ax.set_title("Fashion-MNIST split ratio: sample size vs fit time")
    ax.grid(alpha=0.3)
    ax.margins(x=0.08, y=0.12)
    fig.tight_layout()
    fig.savefig(output / "sample_size_vs_fit_time.png", dpi=160)
    plt.close(fig)


def run(data_dir, shared_indices_path, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "indices").mkdir(exist_ok=True)
    (output / "models").mkdir(exist_ok=True)

    X, y, X_test, y_test = load_fashion_files(data_dir.resolve())
    if shared_indices_path:
        source = read_shared_indices(shared_indices_path.resolve(), y)
        source_status = "official_shared_indices_from_zhang_yi"
        source_file = str(shared_indices_path.resolve())
    else:
        source = provisional_source_indices(y, y_test)
        source_status = "provisional_seed42_indices_replace_before_final_submission"
        source_file = None
    validate_source_indices(source, y, y_test)
    splits = make_comparison_splits(source, y)
    validate_comparison_splits(splits, source)

    save_indices(output / "source_fashion_indices.npz", **source)
    rows = []
    pipeline_settings = {"dataset": "fashion", "hog": HOG_SETTINGS}
    for split_id, indices in splits.items():
        index_path = output / "indices" / f"{split_id}.npz"
        save_indices(index_path, **indices)
        print(f"Training {split_id}: {len(indices['train'])} samples", flush=True)
        model = build_pipeline(MODEL_PARAMETERS, pipeline_settings)
        started = perf_counter()
        model.fit(X[indices["train"]], y[indices["train"]])
        fit_seconds = perf_counter() - started

        train_prediction = model.predict(X[indices["train"]])
        validation_prediction = model.predict(X[indices["val"]])
        train_accuracy = accuracy_score(y[indices["train"]], train_prediction)
        validation_accuracy = accuracy_score(y[indices["val"]], validation_prediction)
        model_path = output / "models" / f"{split_id}_pixels_linear_C1.joblib"
        joblib.dump(model, model_path)
        rows.append({
            "dataset": "Fashion-MNIST",
            "split_id": split_id,
            "development_split": SPLITS[split_id]["ratio"],
            "source_status": source_status,
            "seed": SEED,
            "n_train": len(indices["train"]),
            "n_validation": len(indices["val"]),
            "n_test": len(indices["test"]),
            "train_class_counts": json.dumps(class_counts(y, indices["train"]), sort_keys=True),
            "validation_class_counts": json.dumps(class_counts(y, indices["val"]), sort_keys=True),
            "test_class_counts": json.dumps(class_counts(y_test, indices["test"]), sort_keys=True),
            "feature": "pixels_784d_scaled_0_1",
            "kernel": "linear",
            "C": 1,
            "dimensions": int(model.steps[-1][1].n_features_in_),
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

    save_table(output / "fashion_split_comparison_validation.csv", rows)
    save_class_counts(output / "fashion_split_class_counts.csv", y, y_test, splits)
    plot_comparisons(output, rows)
    save_json(output / "experiment_conditions.json", {
        "stage": "validation_only",
        "source_status": source_status,
        "shared_indices_file": source_file,
        "data_directory": str(data_dir.resolve()),
        "seed": SEED,
        "development_samples": 10000,
        "fixed_test_samples": 2000,
        "model": MODEL_PARAMETERS,
        "pixel_scaling": "uint8 divided by 255; no StandardScaler",
        "test_evaluated": False,
        "data_fingerprint": fingerprint(
            X[source["dev"]], y[source["dev"]],
            X_test[source["test"]], y_test[source["test"]],
        ),
        "timing": "wall time for pipeline feature processing + model.fit; excludes prediction, I/O and plotting",
    })
    save_json(output / "environment.json", {
        "time": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": SEED,
        "libraries": {
            package: version(package)
            for package in ["numpy", "pandas", "scikit-learn", "scikit-image", "matplotlib", "joblib"]
        },
    })
    print(f"Member 1 Fashion validation complete: {output}")
    print(f"Index status: {source_status}")
    print("Test set was not predicted or evaluated.")


def main(argv=None):
    args = parse_args(argv)
    run(args.data_dir, args.fashion_indices, args.output)


if __name__ == "__main__":
    main()
