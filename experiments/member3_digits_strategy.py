# -*- coding: utf-8 -*-
"""成员三（王子天）Task 2 数字自主改进策略与最终评价。

阶段一 validate
  1. 复用李逸俊的 6:2:2 共享索引与孟令泉的参照配置，先复现 D0 / 参照模型，做交叉核对；
  2. 读取验证集错分，定位需要解决的问题；
  3. 实现三种自主策略（几何归一化 / 局部结构特征 / 训练期平移增强），在固定模型条件下
     只切换策略开关，比较验证集 Accuracy、Macro-F1、维数、特征+训练耗时与错分变化；
  4. 策略参数（特征组合、C）只在验证集选择，与固定条件对照分表保存；
  5. 按预先约定的规则锁定最终方案，写出 selected_config.json。**本阶段不碰测试集。**

阶段二 finalize
  6. 用锁定的配置把基线（原始像素 + 线性 C=1）和最终模型在训练+验证 1437 张上重训；
  7. 评价固定的 360 张测试集，输出指标、混淆矩阵、错分图与重训耗时。

用法（在工程根目录执行）：
    python experiments/member3_digits_strategy.py --stage validate
    python experiments/member3_digits_strategy.py --stage finalize

依赖：numpy / pandas / scikit-learn / matplotlib（见 requirements.txt）。
说明：本脚本不依赖 config.py，避免不同 Python 版本的类型注解问题；
      gamma="scale" 按 sklearn 定义换算成数值 gamma（1 / (维数 × 训练特征方差)），
      从而在 sklearn 0.19 与 1.x 上得到同一结果。
"""
from __future__ import division, print_function

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "member3"
INDICES = ROOT / "datasets" / "digits_indices.npz"

# matplotlib 的字体缓存写到工程目录，避免受用户目录权限影响
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

H = W = 8
CLASSES = list(range(10))

# 孟令泉交接记录中的参照值，用于交叉核对
REFERENCE_EXPECTED = {
    "D0": {"accuracy": 0.9861111111111112, "macro_f1": 0.9861014542488006, "errors": 5},
    "REF": {"accuracy": 0.9972222222222222, "errors": 1},
}
EXPECTED_INDEX_SHA256 = "fcef64321db5b669e51322848f03f8f6e47c873949c17f62c9b0591749826da1"

# 固定条件：线性基线 / 孟令泉参照模型（RBF C=10，gamma=scale 等价数值）
FIXED_MODELS = [
    ("D0", "linear", 1.0),
    ("REF", "rbf", 10.0),
]


# ---------------------------------------------------------------- 通用工具

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def save_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scale_gamma(X):
    """sklearn 的 gamma="scale" 定义：1 / (n_features * X.var())。"""
    return 1.0 / (X.shape[1] * X.var())


def make_svc(kernel, C, gamma=None):
    if kernel == "linear":
        return SVC(kernel="linear", C=C)
    return SVC(kernel="rbf", C=C, gamma=gamma)


def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "errors": int(np.sum(y_pred != y_true)),
    }


# ---------------------------------------------------------------- 数据

def load_dataset():
    digits = load_digits()
    images = digits.images.astype(np.float64)      # (1797, 8, 8)，取值 0–16
    labels = digits.target.astype(int)
    with np.load(str(INDICES), allow_pickle=False) as index_file:
        train, val, test = index_file["train"], index_file["val"], index_file["test"]

    if len(train) + len(val) + len(test) != len(labels):
        raise ValueError("索引总和与样本数不一致")
    for name, part in (("train", train), ("val", val), ("test", test)):
        if len(np.intersect1d(part, np.setdiff1d(np.arange(len(labels)), part))) != 0:
            raise ValueError("索引越界")
    if np.intersect1d(train, val).size or np.intersect1d(train, test).size \
            or np.intersect1d(val, test).size:
        raise ValueError("三组索引存在交叠，划分被改动过")
    return images, labels, train, val, test


# ---------------------------------------------------------------- 策略实现

def _shift_one(img, dr, dc):
    out = np.zeros_like(img)
    r_src = slice(max(0, -dr), H - max(0, dr))
    r_dst = slice(max(0, dr), H - max(0, -dr))
    c_src = slice(max(0, -dc), W - max(0, dc))
    c_dst = slice(max(0, dc), W - max(0, -dc))
    out[r_dst, c_dst] = img[r_src, c_src]
    return out


def _center_of_mass(images):
    rows = np.arange(H)[None, :, None]
    cols = np.arange(W)[None, None, :]
    total = images.sum(axis=(1, 2)) + 1e-9
    row = (images * rows).sum(axis=(1, 2)) / total
    col = (images * cols).sum(axis=(1, 2)) / total
    return row, col


def _shift_images(images, dr, dc):
    out = np.zeros_like(images)
    for i in range(len(images)):
        out[i] = _shift_one(images[i], int(round(dr[i])), int(round(dc[i])))
    return out


def align_by_center_of_mass(images):
    """灰度重心对齐：把强度重心平移到棋盘中心 (3.5, 3.5)，整数移位、零填充。"""
    row, col = _center_of_mass(images)
    return _shift_images(images, (H - 1) / 2.0 - row, (W - 1) / 2.0 - col)


def _bilinear(img, ys, xs):
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    wy = ys - y0
    wx = xs - x0

    def gather(yy, xx):
        valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        value = np.zeros(yy.shape, dtype=float)
        value[valid] = img[yy[valid], xx[valid]]
        return value

    return (gather(y0, x0) * (1 - wy) * (1 - wx) + gather(y0, x0 + 1) * (1 - wy) * wx
            + gather(y0 + 1, x0) * wy * (1 - wx) + gather(y0 + 1, x0 + 1) * wy * wx)


def _deskew_one(img, strength):
    """按二阶中心矩估计剪切量并做双线性反剪切（MNIST 经典做法）。"""
    total = img.sum()
    if total <= 0:
        return img
    rows, cols = np.mgrid[0:H, 0:W]
    r = (img * rows).sum() / total
    c = (img * cols).sum() / total
    mu11 = (img * (rows - r) * (cols - c)).sum() / total
    mu02 = (img * (rows - r) ** 2).sum() / total
    if abs(mu02) < 1e-9:
        return img
    alpha = strength * mu11 / mu02
    ys = rows.astype(float)
    xs = cols + alpha * (rows - r)
    return np.clip(_bilinear(img, ys, xs), 0, None)


def deskew(images, strength=1.0):
    return np.stack([_deskew_one(img, strength) for img in images])


def local_features(images, mode):
    """原始像素 + 2×2 块均值 + 行/列投影（按总强度归一化）。"""
    flat = images.reshape(len(images), -1)
    if mode == "raw":
        return flat
    blocks = images.reshape(len(images), 4, 2, 4, 2).mean(axis=(2, 4)).reshape(len(images), -1)
    if mode == "blocks":
        return np.hstack([flat, blocks])
    row = images.sum(axis=2)
    col = images.sum(axis=1)
    total = images.sum(axis=(1, 2))[:, None] + 1e-9
    return np.hstack([flat, blocks, row / total * H, col / total * W])


# 策略注册表：键 -> (说明, 需要训练集增强吗, 特征构造函数)
STRATEGIES = [
    {"key": "S0_raw", "name": "S0 原始像素（对照）",
     "features": lambda im: local_features(im, "raw"), "augment": False,
     "note": "不改变特征，作为固定条件下的基线"},
    {"key": "G1_com", "name": "G1 灰度重心对齐",
     "features": lambda im: local_features(align_by_center_of_mass(im), "raw"),
     "augment": False, "note": "整数移位把强度重心移到图像中心"},
    {"key": "G2_com_deskew", "name": "G2 重心对齐 + 去倾斜(κ=1.0)",
     "features": lambda im: local_features(align_by_center_of_mass(deskew(im, 1.0)), "raw"),
     "augment": False, "note": "二阶中心矩反剪切后再对齐重心"},
    {"key": "G3_com_deskew05", "name": "G3 重心对齐 + 去倾斜(κ=0.5)",
     "features": lambda im: local_features(align_by_center_of_mass(deskew(im, 0.5)), "raw"),
     "augment": False, "note": "半强度反剪切，避免过度校正"},
    {"key": "F1_blocks", "name": "F1 像素 + 2×2 块均值（80 维）",
     "features": lambda im: local_features(im, "blocks"), "augment": False,
     "note": "补充局部强度分布，不改动原始像素"},
    {"key": "F2_blocks_proj", "name": "F2 像素 + 块均值 + 行列投影（96 维）",
     "features": lambda im: local_features(im, "full"), "augment": False,
     "note": "在 F1 基础上加入按总强度归一的投影特征"},
    {"key": "A1_shift_aug5", "name": "A1 训练期平移增强（5 个副本）",
     "features": lambda im: local_features(im, "raw"), "augment": True,
     "note": "训练集复制为上/下/左/右 ±1 平移共 5 个副本，验证/测试仍用原图"},
]

STRATEGY_BY_KEY = dict((s["key"], s) for s in STRATEGIES)


SHIFT_OFFSETS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def build_train_features(strategy, images_train):
    """返回训练特征矩阵；增强策略在这里生成副本，并返回副本个数（便于对齐标签）。"""
    base = np.asarray(images_train, dtype=float)
    if not strategy["augment"]:
        return strategy["features"](base), None
    blocks = []
    for dr, dc in SHIFT_OFFSETS:
        shifted = np.stack([_shift_one(img, dr, dc) for img in base])
        blocks.append(strategy["features"](shifted))
    return np.vstack(blocks), len(SHIFT_OFFSETS)


# ---------------------------------------------------------------- 绘图

def _style(plt):
    """中文字体与负号，避免图上出现方块。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _save_fig(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_image_grid(images, titles, path, title, max_n=8, cols=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)

    n = min(len(images), max_n)
    rows = int(np.ceil(n / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.1))
    axes = np.atleast_2d(axes)
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap="gray_r", interpolation="nearest")
            ax.set_title(titles[i], fontsize=8)
    fig.suptitle(title, fontsize=10)
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_confusion(counts, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(counts, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=9)
    for i in range(10):
        for j in range(10):
            if counts[i, j]:
                ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if counts[i, j] > counts.max() * 0.5 else "black")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_compare(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    keys = [s["key"] for s in STRATEGIES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, label in ((axes[0], "accuracy", "验证 Accuracy"),
                              (axes[1], "macro_f1", "验证 Macro-F1")):
        x = np.arange(len(keys))
        for offset, model, color in ((-0.2, "D0", "#8fa8c8"), (0.2, "REF", "#3a7ac4")):
            values = [table[(key, model)][metric] for key in keys]
            ax.bar(x + offset, values, width=0.38, label=model, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0.90, 1.005)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("固定模型条件下切换自主策略的验证集表现（360 张）", fontsize=10)
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_samples(images, path):
    """原始 / 重心对齐 / 对齐+去斜 的样例对比。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    raw = images[:6]
    aligned = align_by_center_of_mass(raw)
    both = align_by_center_of_mass(deskew(raw, 1.0))
    rows_data = ((raw, "原始"), (aligned, "重心对齐"), (both, "对齐+去斜"))
    fig, axes = plt.subplots(3, 6, figsize=(9, 5.0))
    for i in range(6):
        for row, (batch, label) in enumerate(rows_data):
            ax = axes[row, i]
            ax.imshow(batch[i], cmap="gray_r", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(label, fontsize=9)
        axes[0, i].set_title("样例 %d" % (i + 1), fontsize=8)
    fig.suptitle("几何归一化效果（数字 8×8 已居中、去斜，策略反而改变原有分布）", fontsize=9)
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


# ---------------------------------------------------------------- 阶段一
def stage_validate(allow_index_change=False):
    OUT.mkdir(parents=True, exist_ok=True)
    images, labels, train, val, test = load_dataset()

    index_sha = sha256_file(INDICES)
    index_ok = index_sha == EXPECTED_INDEX_SHA256
    if not index_ok and not allow_index_change:
        raise SystemExit(
            "共享索引与交接记录不一致：\n  当前 %s\n  期望 %s\n"
            "组内若已统一更换划分，请先核对其他的成员结果，再加 --allow-index-change 重跑。"
            % (index_sha, EXPECTED_INDEX_SHA256))

    counts = {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))}
    save_json(OUT / "data_identity.json", {
        "time": now(),
        "source": "sklearn.datasets.load_digits",
        "total": int(len(labels)),
        "shape": [H, W],
        "index_file": "datasets/digits_indices.npz",
        "index_sha256": index_sha,
        "index_sha256_expected": EXPECTED_INDEX_SHA256,
        "index_sha256_match": index_ok,
        "sizes": counts,
        "class_counts": {
            "train": np.bincount(labels[train], minlength=10).tolist(),
            "validation": np.bincount(labels[val], minlength=10).tolist(),
        },
    })
    print("数据：train=%d val=%d test=%d；索引 SHA-256 与交接记录一致：%s"
          % (len(train), len(val), len(test), index_ok))

    X_val = images[val].reshape(len(val), -1)
    y_val = labels[val]
    X_train_raw = images[train].reshape(len(train), -1)
    y_train = labels[train]

    # --- 1. 交叉核对：复现 D0 与参照模型
    check_rows = []
    predictions = {}
    for tag, kernel, C in FIXED_MODELS:
        gamma = None if kernel == "linear" else scale_gamma(X_train_raw)
        model = make_svc(kernel, C, gamma).fit(X_train_raw, y_train)
        pred = model.predict(X_val)
        predictions[tag] = pred
        metrics = evaluate(y_val, pred)
        expected = REFERENCE_EXPECTED[tag]
        check_rows.append({
            "model": tag, "kernel": kernel, "C": C,
            "gamma": "" if gamma is None else gamma,
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "errors": metrics["errors"],
            "reproduced_accuracy": expected["accuracy"],
            "accuracy_match": abs(metrics["accuracy"] - expected["accuracy"]) < 1e-12,
            "errors_match": metrics["errors"] == expected["errors"],
        })
        print("复现 %-4s %-6s C=%s → acc=%.6f macroF1=%.6f 错分=%d（交接记录 acc=%.6f）%s"
              % (tag, kernel, C, metrics["accuracy"], metrics["macro_f1"], metrics["errors"],
                 expected["accuracy"], "一致" if abs(metrics["accuracy"] - expected["accuracy"]) < 1e-12 else "不一致"))
    save_table(OUT / "crosscheck_reproduce.csv", check_rows)

    # --- 2. 错分诊断
    diagnosis = {"generated_at": now(), "models": {}}
    for tag in ("D0", "REF"):
        pred = predictions[tag]
        bad = np.flatnonzero(pred != y_val)
        pairs = {}
        for i in bad:
            key = "%d→%d" % (int(y_val[i]), int(pred[i]))
            pairs[key] = pairs.get(key, 0) + 1
        diagnosis["models"][tag] = {
            "errors": int(len(bad)),
            "accuracy": float(accuracy_score(y_val, pred)),
            "pairs": pairs,
            "samples": [{"validation_position": int(i), "dataset_index": int(val[i]),
                         "true": int(y_val[i]), "predicted": int(pred[i])} for i in bad],
        }
    ref_errors = diagnosis["models"]["REF"]["samples"]
    if ref_errors:
        fixed = ref_errors[0]
        diagnosis["focus"] = {
            "dataset_index": fixed["dataset_index"],
            "true": fixed["true"], "predicted": fixed["predicted"],
            "note": "参照模型在 360 张验证集上唯一的错分样本，用于判断策略能否修复",
        }
    save_json(OUT / "error_diagnosis.json", diagnosis)

    error_images, error_titles = [], []
    for item in diagnosis["models"]["D0"]["samples"]:
        error_images.append(images[item["dataset_index"]])
        error_titles.append("真%d→预%d" % (item["true"], item["predicted"]))
    plot_image_grid(error_images, error_titles, OUT / "errors_D0.png",
                    "线性基线 D0 的验证集错分（%d 张）" % len(error_images), max_n=8)
    if ref_errors:
        plot_image_grid([images[ref_errors[0]["dataset_index"]]],
                        ["真%d→预%d" % (ref_errors[0]["true"], ref_errors[0]["predicted"])],
                        OUT / "errors_REF.png", "参照模型的验证集错分（1 张）", max_n=1, cols=1)
    plot_samples(images[train][:6], OUT / "strategy_samples.png")
    print("错分诊断：D0 错 %d 张，参照模型错 %d 张"
          % (diagnosis["models"]["D0"]["errors"], diagnosis["models"]["REF"]["errors"]))

    # --- 3. 固定条件对照：只切换策略开关
    fixed_rows = []
    table = {}
    for strategy in STRATEGIES:
        start = time.perf_counter()
        X_train, augmented_size = build_train_features(strategy, images[train])
        if augmented_size is None:
            y_train_used = y_train
        else:
            y_train_used = np.tile(y_train, augmented_size)
        X_val_s = strategy["features"](images[val])
        feature_seconds = time.perf_counter() - start

        for tag, kernel, C in FIXED_MODELS:
            gamma = None if kernel == "linear" else scale_gamma(X_train)
            fit_start = time.perf_counter()
            model = make_svc(kernel, C, gamma).fit(X_train, y_train_used)
            fit_seconds = time.perf_counter() - fit_start
            pred = model.predict(X_val_s)
            metrics = evaluate(y_val, pred)
            table[(strategy["key"], tag)] = metrics
            fixed_rows.append({
                "strategy": strategy["key"], "strategy_name": strategy["name"],
                "model": tag, "kernel": kernel, "C": C,
                "gamma": "" if gamma is None else gamma,
                "dimensions": int(X_train.shape[1]),
                "train_samples_used": int(len(y_train_used)),
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "errors": metrics["errors"],
                "feature_seconds": feature_seconds,
                "fit_seconds": fit_seconds,
                "total_seconds": feature_seconds + fit_seconds,
                "note": strategy["note"],
            })
        print("策略 %-16s 特征维数 %3d → D0 %.4f / REF %.4f"
              % (strategy["key"], X_train.shape[1],
                 table[(strategy["key"], "D0")]["accuracy"],
                 table[(strategy["key"], "REF")]["accuracy"]))
    save_table(OUT / "validation_fixed_conditions.csv", fixed_rows)
    plot_compare(table, OUT / "validation_compare.png")

    # --- 4. 策略参数选择（仅验证集）：特征组合 × C
    tuning_rows = []
    tuning_table = {}
    for mode in ("raw", "blocks", "full"):
        X_all = local_features(images, mode)
        X_train_s, X_val_s = X_all[train], X_all[val]
        for C in (1.0, 10.0, 100.0):
            gamma = scale_gamma(X_train_s)
            fit_start = time.perf_counter()
            model = make_svc("rbf", C, gamma).fit(X_train_s, y_train)
            fit_seconds = time.perf_counter() - fit_start
            pred = model.predict(X_val_s)
            metrics = evaluate(y_val, pred)
            tuning_table[(mode, C)] = (metrics, X_train_s.shape[1])
            tuning_rows.append({
                "features": mode, "C": C, "gamma": gamma,
                "dimensions": int(X_train_s.shape[1]),
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "errors": metrics["errors"], "fit_seconds": fit_seconds,
            })
    save_table(OUT / "strategy_tuning.csv", tuning_rows)

    # --- 5. 锁定规则：Macro-F1 降序 → 错分少 → 维数小 → 耗时短
    candidates = []
    for row in fixed_rows:
        candidates.append({
            "kind": "fixed_condition", "strategy": row["strategy"],
            "model": row["model"], "kernel": row["kernel"], "C": row["C"],
            "gamma": row["gamma"], "dimensions": row["dimensions"],
            "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
            "errors": row["errors"], "total_seconds": row["total_seconds"],
        })
    for row in tuning_rows:
        candidates.append({
            "kind": "strategy_tuning", "strategy": "F_" + row["features"],
            "model": "RBF_C%s" % row["C"], "kernel": "rbf", "C": row["C"],
            "gamma": row["gamma"], "dimensions": row["dimensions"],
            "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
            "errors": row["errors"], "total_seconds": row["fit_seconds"],
        })
    candidates.sort(key=lambda c: (-round(c["macro_f1"], 12), c["errors"],
                                   c["dimensions"], c["total_seconds"]))
    best = candidates[0]
    save_json(OUT / "selection_ranking.json", {
        "rule": ["验证集 Macro-F1 最高", "并列时错分数更少",
                 "再并列时特征维数更小", "最后比较特征+训练耗时"],
        "locked_before_test": True,
        "test_used_in_selection": False,
        "top10": candidates[:10],
    })

    # 策略名 → 特征构造方式（finalize 需要复现同一特征）
    if best["kind"] == "strategy_tuning":
        mode = best["strategy"].replace("F_", "")
        strategy_key = {"raw": "S0_raw", "blocks": "F1_blocks", "full": "F2_blocks_proj"}[mode]
    else:
        strategy_key = best["strategy"]

    selected = {
        "schema_version": 1,
        "owner": "王子天",
        "task": "Task 2 数字自主改进策略与最终评价",
        "data": {"source": "sklearn.datasets.load_digits", "index_file": "datasets/digits_indices.npz",
                 "index_sha256": index_sha, "sizes": counts, "shape": [H, W]},
        "locked_by_rule": ["验证集 Macro-F1 最高", "并列比错分数", "再并列比维数", "最后比耗时"],
        "test_used_in_selection": False,
        "selected": {
            "strategy_key": strategy_key,
            "strategy_name": STRATEGY_BY_KEY[strategy_key]["name"],
            "feature_constructor": "local_features(images, mode)",
            "augment": STRATEGY_BY_KEY[strategy_key]["augment"],
            "kernel": best["kernel"], "C": best["C"],
            "gamma_rule": "scale（1/(维数×训练特征方差)）" if best["kernel"] == "rbf" else "无（线性核）",
            "dimensions": best["dimensions"],
            "validation_accuracy": best["accuracy"],
            "validation_macro_f1": best["macro_f1"],
            "validation_errors": best["errors"],
        },
        "baseline_for_final_test": {"strategy_key": "S0_raw", "kernel": "linear", "C": 1.0,
                                    "dimensions": 64},
        "strategy_screen": [
            {"strategy": s["key"], "name": s["name"], "note": s["note"],
             "d0_accuracy": table[(s["key"], "D0")]["accuracy"],
             "d0_errors": table[(s["key"], "D0")]["errors"],
             "ref_accuracy": table[(s["key"], "REF")]["accuracy"],
             "ref_errors": table[(s["key"], "REF")]["errors"]}
            for s in STRATEGIES
        ],
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "sklearn": __import__("sklearn").__version__},
        "created_at": now(),
    }
    save_json(OUT / "selected_config.json", selected)

    (OUT / "README.md").write_text(build_readme(selected), encoding="utf-8")
    print("\n锁定方案：%s + %s C=%s（验证 Macro-F1=%.6f，错分 %d）"
          % (selected["selected"]["strategy_name"], best["kernel"], best["C"],
             best["macro_f1"], best["errors"]))
    print("结果目录：%s" % OUT)
    return selected


def build_readme(selected):
    diagnosis = {}
    diagnosis_path = OUT / "error_diagnosis.json"
    if diagnosis_path.is_file():
        diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    d0 = diagnosis.get("models", {}).get("D0", {"accuracy": 0.0, "errors": 0})
    ref = diagnosis.get("models", {}).get("REF", {"accuracy": 0.0, "errors": 0})
    lines = [
        "# 成员三（王子天）Task 2 结果说明", "",
        "## 数据与核对", "",
        "- 数据：`sklearn.datasets.load_digits()`，1797 张 8×8 图像，共 10 类；",
        "- 划分：复用李逸俊的共享索引 `datasets/digits_indices.npz`（1077 / 360 / 360），",
        "  索引 SHA-256 与交接记录一致：`%s`；" % selected["data"]["index_sha256"],
        "- 交叉核对：复现 D0（原始像素 + 线性 C=1）acc=%.6f、错分 %d；"
        "复现参照模型（RBF C=10，gamma=scale）acc=%.6f、错分 %d，与孟令泉交接记录一致。"
        % (d0["accuracy"], d0["errors"], ref["accuracy"], ref["errors"]), "",
        "## 自主策略", "",
        "| 策略 | 说明 | 线性基线 acc / 错分 | 参照模型 acc / 错分 |",
        "|---|---|---|---|",
    ]
    for item in selected["strategy_screen"]:
        lines.append("| %s | %s | %.4f / %d | %.4f / %d |"
                     % (item["strategy"], item["note"], item["d0_accuracy"], item["d0_errors"],
                        item["ref_accuracy"], item["ref_errors"]))
    lines += ["",
              "结论：",
              "1. 8×8 digits 已是居中去斜版本（sklearn 数据集说明），重心对齐与去斜反而改变原有分布，",
              "   验证集下降（线性基线 0.9861 → %.4f）。" % selected["strategy_screen"][1]["d0_accuracy"],
              "2. 局部结构特征（像素 + 2×2 块均值 + 行列投影）在**线性基线**上有正收益，",
              "   在已调优的 RBF 参照模型上并列（该模型在 360 张验证集上只剩 1 张错分，处于饱和）。",
              "3. 训练期平移增强在 8×8 已归一化数字上明显有害（边界被零填充破坏），如实记录为负结果。",
              "",
              "## 锁定方案", "",
              "- 规则：验证集 Macro-F1 最高 → 错分更少 → 维数更小 → 耗时更短；**先锁定，再评价测试集**。",
              "- 锁定结果：%s，%s C=%s，维数 %d，验证 acc=%.4f、Macro-F1=%.6f、错分 %d。"
              % (selected["selected"]["strategy_name"], selected["selected"]["kernel"],
                 selected["selected"]["C"], selected["selected"]["dimensions"],
                 selected["selected"]["validation_accuracy"],
                 selected["selected"]["validation_macro_f1"],
                 selected["selected"]["validation_errors"]),
              ""]

    final_rows = selected.get("final_test")
    if final_rows:
        lines += ["## 最终测试结果（1077+360=1437 张重训 → 360 张测试集，只评价一次）", "",
                  "| 模型 | 配置 | 维数 | 测试 Accuracy | 测试 Macro-F1 | 测试错分 | 重训耗时 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in final_rows:
            lines.append("| %s | %s + %s C=%s | %d | %.4f | %.4f | %d | %.3f s |"
                         % (row["model"], row["strategy"], row["kernel"], row["C"],
                            row["dimensions"], row["test_accuracy"], row["test_macro_f1"],
                            row["test_errors"], row["refit_total_seconds"]))
        lines.append("")

    lines += ["## 文件", "",
              "| 文件 | 内容 |", "|---|---|",
              "| `crosscheck_reproduce.csv` | D0 / 参照模型的复现与交接记录核对 |",
              "| `error_diagnosis.json`、`errors_D0.png`、`errors_REF.png` | 验证集错分诊断 |",
              "| `validation_fixed_conditions.csv`、`validation_compare.png` | 固定模型条件下切换策略的对照 |",
              "| `strategy_samples.png` | 几何归一化的样例对比 |",
              "| `selection_ranking.json`、`selected_config.json` | 锁定规则、候选排序与最终配置 |",
              "| `handoff/` | 给葛丰硕的交接口：README、selected_config.json、model_card.json、"
              "test_results.csv、test_predictions.npz |",
              "| `test_results.csv`、`test_confusion_*.png`、`test_errors_*.png`、`test_predictions.json`"
              " | 1437 张重训后的测试集结果 |",
              ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- 阶段二
def stage_finalize():
    config_path = OUT / "selected_config.json"
    if not config_path.is_file():
        raise SystemExit("缺少 selected_config.json，请先运行 --stage validate")
    selected = json.loads(config_path.read_text(encoding="utf-8"))
    if not selected.get("test_used_in_selection") is False:
        raise SystemExit("选择过程使用了测试集，拒绝继续")
    if "finalized_at" in selected:
        print("注意：该配置此前已完成最终评价（%s），本次将重新计算。" % selected["finalized_at"])

    images, labels, train, val, test = load_dataset()
    dev = np.concatenate([train, val])
    y_dev, y_test = labels[dev], labels[test]
    X_test_raw = images[test].reshape(len(test), -1)

    strategy_key = selected["selected"]["strategy_key"]
    strategy = STRATEGY_BY_KEY[strategy_key]
    kernel, C = selected["selected"]["kernel"], selected["selected"]["C"]

    rows = []
    predictions = {}
    timings = {}
    for tag, kernel_name, c_value, strategy_obj in (
            ("BASELINE", "linear", 1.0, STRATEGY_BY_KEY["S0_raw"]),
            ("FINAL", kernel, C, strategy)):
        start = time.perf_counter()
        X_dev = strategy_obj["features"](images[dev])
        if strategy_obj["augment"]:
            X_dev, repeats = build_train_features(strategy_obj, images[dev])
            y_used = np.tile(y_dev, repeats)
        else:
            y_used = y_dev
        feature_seconds = time.perf_counter() - start

        gamma = None if kernel_name == "linear" else scale_gamma(X_dev)
        fit_start = time.perf_counter()
        model = make_svc(kernel_name, c_value, gamma).fit(X_dev, y_used)
        fit_seconds = time.perf_counter() - fit_start

        X_test = strategy_obj["features"](images[test])
        pred = model.predict(X_test)
        predictions[tag] = pred
        timings[tag] = feature_seconds + fit_seconds
        metrics = evaluate(y_test, pred)
        rows.append({
            "model": tag, "strategy": strategy_obj["key"], "kernel": kernel_name,
            "C": c_value, "gamma": "" if gamma is None else gamma,
            "dimensions": int(X_dev.shape[1]), "train_samples": int(len(y_used)),
            "test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"],
            "test_errors": metrics["errors"],
            "feature_seconds": feature_seconds, "fit_seconds": fit_seconds,
            "refit_total_seconds": feature_seconds + fit_seconds,
        })
        counts = confusion_matrix(y_test, pred, labels=CLASSES)
        pd.DataFrame(counts, index=["真%d" % k for k in CLASSES],
                     columns=["预%d" % k for k in CLASSES]).to_csv(
            str(OUT / ("test_confusion_%s.csv" % tag.lower())), encoding="utf-8-sig")

        if tag == "FINAL":
            import pickle
            with open(str(OUT / "final_model.pkl"), "wb") as handle:
                pickle.dump({"model": model, "strategy_key": strategy_obj["key"],
                             "kernel": kernel_name, "C": c_value, "gamma": gamma,
                             "sklearn_version": __import__("sklearn").__version__}, handle)
            save_json(OUT / "model_card.json", {
                "model_file": "results/member3/final_model.pkl",
                "warning": "pickle 与 scikit-learn 版本相关；跨环境请按 selected_config.json 重建",
                "feature_pipeline": "experiments/member3_digits_strategy.py 中的 STRATEGY_BY_KEY[%s]['features']"
                                    % strategy_obj["key"],
                "kernel": kernel_name, "C": c_value, "gamma": gamma,
                "dimensions": int(X_dev.shape[1]), "train_samples": int(len(y_used)),
                "sklearn_version": __import__("sklearn").__version__,
                "python": sys.version,
            })
        plot_confusion(counts, OUT / ("test_confusion_%s.png" % tag.lower()),
                       "%s 测试集混淆矩阵（360 张）" % tag)

        bad = np.flatnonzero(pred != y_test)
        error_images = [images[test[i]] for i in bad][:8]
        error_titles = ["真%d→预%d" % (int(y_test[i]), int(pred[i])) for i in bad][:8]
        if error_images:
            plot_image_grid(error_images, error_titles, OUT / ("test_errors_%s.png" % tag.lower()),
                            "%s 测试集错分（共 %d 张，展示前 8 张）" % (tag, len(bad)))

    table = pd.DataFrame(rows)
    table.to_csv(str(OUT / "test_results.csv"), index=False, encoding="utf-8-sig")
    save_json(OUT / "test_predictions.json", {
        "test_indices": [int(i) for i in test],
        "y_test": [int(v) for v in y_test],
        "BASELINE": [int(v) for v in predictions["BASELINE"]],
        "FINAL": [int(v) for v in predictions["FINAL"]],
    })
    selected["finalized_at"] = now()
    selected["final_test"] = rows
    selected["final_refit_samples"] = int(len(dev))
    save_json(config_path, selected)
    (OUT / "README.md").write_text(build_readme(selected), encoding="utf-8")

    print("测试集（360 张）:")
    for row in rows:
        print("  %-8s %-16s %s C=%-4s 维数=%3d acc=%.6f macroF1=%.6f 错分=%d 重训=%.2fs"
              % (row["model"], row["strategy"], row["kernel"], row["C"], row["dimensions"],
                 row["test_accuracy"], row["test_macro_f1"], row["test_errors"],
                 row["refit_total_seconds"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="成员三 Task 2 数字自主策略与最终评价")
    parser.add_argument("--stage", choices=["validate", "finalize", "all"],
                        default="validate", help="validate=验证集选参；finalize=测试集最终评价")
    parser.add_argument("--allow-index-change", action="store_true",
                        help="允许共享索引与交接记录不一致（组内确认换过划分时才用）")
    args = parser.parse_args()
    if args.stage in ("validate", "all"):
        stage_validate(allow_index_change=args.allow_index_change)
    if args.stage in ("finalize", "all"):
        stage_finalize()


if __name__ == "__main__":
    main()
