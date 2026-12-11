"""全组方案锁定后，用六个已保存的比例模型评价固定测试集。"""
import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from member1_baseline_split import make_splits
from member1_fashion_split import (
    DEFAULT_DATA_DIR, load_fashion_files, make_comparison_splits,
    read_shared_indices, validate_source_indices,
)
from utils import fingerprint, read_json, save_table


def evaluate(folder, dataset, X_test, y_test, splits):
    source = folder / f"{dataset}_split_comparison_validation.csv"
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(splits) or {row["split_id"] for row in rows} != set(splits):
        raise ValueError(f"验证表的划分编号不一致：{source}")

    for row in rows:
        split = splits[row["split_id"]]
        with np.load(folder / row["indices_file"], allow_pickle=False) as indices:
            if any(not np.array_equal(indices[key], values) for key, values in split.items()):
                raise ValueError(f"保存的索引不一致：{row['split_id']}")
        if any(int(row[column]) != len(split[key]) for column, key in
               (("n_train", "train"), ("n_validation", "val"), ("n_test", "test"))):
            raise ValueError(f"验证表的样本数不一致：{row['split_id']}")

        # 加载本工程验证阶段保存的模型，沿用模型内的预处理。
        model = joblib.load(folder / row["model_file"])
        svm = model.steps[-1][1] if isinstance(model, Pipeline) else model
        if (not isinstance(svm, SVC) or svm.kernel != "linear" or svm.C != 1
                or svm.shape_fit_ != (len(split["train"]), int(row["dimensions"]))):
            raise ValueError(f"模型参数或拟合样本数不一致：{row['split_id']}")
        test = split["test"]
        truth = y_test[test]
        prediction = model.predict(X_test[test])
        row["test_accuracy"] = accuracy_score(truth, prediction)
        row["test_macro_f1"] = f1_score(truth, prediction, average="macro", zero_division=0)
        row["test_status"] = "evaluated_fixed_test"
        row["test_correct"] = int(np.count_nonzero(prediction == truth))
        print(f"{dataset} {row['split_id']}: {row['test_correct']}/{len(truth)}, "
              f"Accuracy={row['test_accuracy']:.4%}, Macro-F1={row['test_macro_f1']:.4%}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fashion-data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    results = ROOT / "results/member1"
    digits = results / "digits_split_comparison"
    fashion = results / "fashion_split_comparison_official"
    X, y = load_digits(return_X_y=True)
    if fingerprint(X, y) != read_json(digits / "experiment_conditions.json")["data_fingerprint"]:
        raise ValueError("digits 数据与验证阶段不一致")

    images, labels, test_images, test_labels = load_fashion_files(args.fashion_data_dir)
    shared = read_shared_indices(ROOT / "datasets/member4_handoff/indices.npz", labels)
    validate_source_indices(shared, labels, test_labels)
    conditions = read_json(fashion / "experiment_conditions.json")
    if (conditions["source_status"] != "official_shared_indices_from_zhang_yi"
            or fingerprint(images[shared["dev"]], labels[shared["dev"]],
                           test_images[shared["test"]], test_labels[shared["test"]])
            != conditions["data_fingerprint"]):
        raise ValueError("Fashion 正式数据或固定索引与验证阶段不一致")

    digits_rows = evaluate(digits, "digits", X, y, make_splits(y))
    fashion_rows = evaluate(fashion, "fashion", test_images, test_labels,
                            make_comparison_splits(shared, labels))
    save_table(digits / "digits_split_comparison_final.csv", digits_rows)
    save_table(fashion / "fashion_split_comparison_final.csv", fashion_rows)


if __name__ == "__main__":
    main()
