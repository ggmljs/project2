"""Task 3 交接基线：8000 训练 / 2000 验证，784 维原始像素 + 线性 SVM，C=1。

只读 results/member4 下已固定的索引，不重新抽样、不碰测试集，输出一份可独立复核的运行记录：
    results/member4/baseline_8000_2000/
        run_record.json          参数、环境、耗时、Accuracy、Macro-F1、指纹
        metrics.csv              单行指标表
        class_metrics.csv        逐类 precision / recall / F1 / support
        classification_report.txt
        confusion_counts.csv     真实类为行、预测类为列
        confusion_matrix.png
        predictions.csv          逐样本真实标签与预测
        model_card.md            人读版运行记录

用法：
    python experiments/member4_baseline_pixels_linear.py
    python experiments/member4_baseline_pixels_linear.py --indices results/member4/indices.npz
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FASHION_NAMES, get_task_config  # noqa: E402
from data import read_idx  # noqa: E402
from model import build_pipeline  # noqa: E402
from utils import fingerprint, record_environment, save_json, save_table  # noqa: E402
from visualize import write_evaluation  # noqa: E402

# 唯一的一组实验参数：原始像素 + 线性核 + C=1，不做标准化、不做 PCA。
# 线性核不使用 gamma；此处保留 sklearn 默认值 "scale"，仅为让 Pipeline 参数合法。
PARAMETERS = {"feature": "pixels", "kernel": "linear", "C": 1,
              "gamma": "scale", "standardize": False, "pca": None}
SETTINGS = {"dataset": "fashion", "hog": {"orientations": 9, "pixels_per_cell": [4, 4],
                                          "cells_per_block": [2, 2], "block_norm": "L2-Hys"}}


def load_split_from_indices(data_dir, indices_path):
    """按固定索引取图；索引是相对官方 IDX 文件的行号。"""
    z = np.load(indices_path)
    X = read_idx(data_dir / "train-images-idx3-ubyte.gz")
    y = read_idx(data_dir / "train-labels-idx1-ubyte.gz")
    Xt = read_idx(data_dir / "t10k-images-idx3-ubyte.gz")
    yt = read_idx(data_dir / "t10k-labels-idx1-ubyte.gz")
    train, val, test = z["train"], z["val"], z["test"]
    dev = z["dev"] if "dev" in z.files else np.sort(np.concatenate([train, val]))
    if len(np.intersect1d(train, val)):
        raise ValueError("train 与 val 索引重叠")
    if not np.array_equal(np.sort(np.concatenate([train, val])), np.sort(dev)):
        raise ValueError("dev 应等于 train ∪ val")
    return (X[train], y[train]), (X[val], y[val]), (Xt[test], yt[test]), dev, test


def main():
    parser = ArgumentParser(description="8000/2000 像素 + 线性 SVM 基线运行记录")
    parser.add_argument("--data-dir", default=str(ROOT / "datasets/fashion"))
    parser.add_argument("--indices", default=str(ROOT / "results/member4/member4_fashion_indices.npz"))
    parser.add_argument("--output", default=str(ROOT / "results/member4/baseline_8000_2000"))
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (train_set, val_set, test_set, dev, test) = load_split_from_indices(
        Path(args.data_dir), Path(args.indices))

    pipeline = build_pipeline(PARAMETERS, SETTINGS)
    started = time.perf_counter()
    pipeline.fit(*train_set)
    fit_seconds = time.perf_counter() - started          # 含像素展开，不含读文件与预测

    preds = pipeline.predict(val_set[0])
    y_true = val_set[1]
    accuracy = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    dimensions = int(pipeline[:-1].transform(val_set[0][:2]).shape[1])

    cfg = get_task_config(3, output=out)
    record_environment(cfg, "baseline")

    counts = confusion_matrix(y_true, preds, labels=np.arange(10))
    pd.DataFrame(counts, index=FASHION_NAMES,
                 columns=FASHION_NAMES).to_csv(out / "confusion_counts.csv", encoding="utf-8-sig")
    write_evaluation(out, "pixels_linear_C1", preds, val_set[0], y_true, FASHION_NAMES, 8)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, preds, labels=np.arange(10), zero_division=0)
    save_table(out / "class_metrics.csv", [
        {"class": FASHION_NAMES[k], "precision": prec[k], "recall": rec[k],
         "f1": f1[k], "support": int(support[k])} for k in range(10)])

    record = {
        "owner": "张艺(member4)",
        "for": "李逸俊 比例对照 / 全组基线复用",
        "dataset": "Fashion-MNIST（本地官方 IDX.gz）",
        "split": {"train": int(len(train_set[0])), "validation": int(len(val_set[1])),
                  "test_subset": int(len(test_set[1])), "dev": int(len(dev))},
        "split_rule": "种子 42：官方训练集分层抽 10000（每类 1000）→ 8:2 分层得 8000/2000；"
                      "官方测试集分层抽 2000（每类 200）",
        "parameters": {"feature": "pixels", "kernel": "linear", "C": 1,
                       "standardize": False, "pca": None, "gamma": "不适用（线性核）"},
        "preprocessing": "uint8 / 255 -> float32，reshape 为 784 维；未做标准化、未做 PCA",
        "dimensions": dimensions,
        "metrics": {"accuracy": accuracy, "macro_f1": macro_f1},
        "timing": {"fit_seconds": fit_seconds,
                   "definition": "wall time，含像素展开与 SVM 拟合，不含读文件与预测"},
        "counts": {"train": int(len(train_set[0])), "validation": int(len(val_set[1]))},
        "errors": int((y_true != preds).sum()),
        "indices_file": str(Path(args.indices).name),
        "indices_keys": ["train", "val", "test", "dev"],
        "data_fingerprint": fingerprint(train_set[0], train_set[1], val_set[0], val_set[1]),
        "seed": cfg.seed,
        "note": "本记录只用于验证集对照；2000 张测试子集未在此评价，最终测试由葛丰硕执行。",
    }
    save_json(out / "run_record.json", record)
    save_table(out / "metrics.csv", [{"model": "pixels_linear_C1", "kernel": "linear", "C": 1,
                                      "dimensions": dimensions, "accuracy": accuracy,
                                      "macro_f1": macro_f1, "fit_seconds": fit_seconds,
                                      "train": len(train_set[0]),
                                      "validation": len(val_set[1])}])

    (out / "model_card.md").write_text(f"""# 8000/2000 原始像素 + 线性 SVM（C=1）基线运行记录

- 数据：本地官方 Fashion-MNIST IDX.gz；种子 42；训练 {len(train_set[0])} / 验证 {len(val_set[1])}；
  测试子集 {len(test_set[1])} 张已固定但**未评价**（归葛丰硕）。
- 索引：`{Path(args.indices).name}`（键 `dev` / `train` / `val` / `test`）。
- 预处理：`uint8 / 255 -> float32`，展平成 784 维；**不标准化、不 PCA**。
- 模型：`SVC(kernel="linear", C=1)`，其余取 scikit-learn 默认。
- 特征维数：{dimensions}。
- 验证 Accuracy：**{accuracy:.4f}**；验证 Macro-F1：**{macro_f1:.4f}**；错分 {(y_true != preds).sum()} / {len(y_true)}。
- 特征 + 训练耗时：{fit_seconds:.2f} s（wall time，含像素展开与拟合，不含读文件与预测）。
- 设备与库：见 `environment_baseline.json`；完整配置见 `run_config_baseline.json`。
- 数据指纹：`{record['data_fingerprint'][:16]}…`（重跑应一致）。
""", encoding="utf-8")

    print(f"baseline complete: {out}")
    print(f"dimensions={dimensions} accuracy={accuracy:.4f} macro_f1={macro_f1:.4f} "
          f"fit_seconds={fit_seconds:.2f}")
    print(f"errors={int((y_true != preds).sum())}/{len(y_true)}")


if __name__ == "__main__":
    main()
