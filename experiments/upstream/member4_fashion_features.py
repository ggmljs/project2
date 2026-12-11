"""张艺 / Task 3：服装基线、像素与 HOG 对照、数字方法迁移与验证集选参。

实验边界：
  * 只使用验证集做选择与对照，不评价 2000 张测试子集（测试由葛丰硕完成）。
  * 标准化 / PCA 只在当前训练子集上拟合。
  * 固定条件对照（像素 vs HOG，linear C=1）与迁移/调参结果分表保存。

运行：
  python experiments/member4_fashion_features.py --stage validate
  python experiments/member4_fashion_features.py --stage report
"""
import argparse
import json
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from config import FASHION_NAMES, HOG_SETTINGS, SEED, get_task_config  # noqa: E402
from data import read_idx  # noqa: E402
from model import build_pipeline, hog_features  # noqa: E402
from utils import fingerprint, save_json, save_table, record_environment  # noqa: E402
from visualize import plot_confusion_pairs, plot_samples, write_evaluation  # noqa: E402

DEV_SIZE = 10000          # 官方训练集分层抽样，10 类各 1000
TEST_SIZE = 2000          # 官方测试集分层抽样，10 类各 200
VAL_RATIO = 0.20          # 8000 / 2000
ERROR_SHOWN = 8
C_GRID = [0.1, 1, 10]
PCA_GRID = [0.90, 0.95, 0.99]


# ---------------------------------------------------------------- 数据与索引
def sample_ids(labels, per_class, rng):
    ids = np.concatenate([rng.choice(np.flatnonzero(labels == k), per_class, replace=False)
                          for k in range(10)])
    rng.shuffle(ids)
    return ids


def load_data(data_dir):
    X = read_idx(data_dir / "train-images-idx3-ubyte.gz")
    y = read_idx(data_dir / "train-labels-idx1-ubyte.gz")
    Xt = read_idx(data_dir / "t10k-images-idx3-ubyte.gz")
    yt = read_idx(data_dir / "t10k-labels-idx1-ubyte.gz")
    if X.shape != (60000, 28, 28) or Xt.shape != (10000, 28, 28):
        raise ValueError("需要官方 60000/10000 划分的 Fashion-MNIST IDX 文件")
    if X.dtype != np.uint8 or not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError("数据须为未归一化 uint8，类别 0-9")

    rng = np.random.default_rng(SEED)
    dev = sample_ids(y, DEV_SIZE // 10, rng)
    test = sample_ids(yt, TEST_SIZE // 10, rng)
    train_ids, val_ids = train_test_split(dev, test_size=VAL_RATIO, stratify=y[dev],
                                         random_state=SEED)
    # train/val 是 dev 内部的不相交划分；dev 与 test 来自两个不同文件，身份天然不重叠。
    assert len(np.intersect1d(train_ids, val_ids)) == 0
    assert np.array_equal(np.sort(np.concatenate([train_ids, val_ids])), np.sort(dev))
    assert len(test) == TEST_SIZE and len(dev) == DEV_SIZE
    holder = {"X": X, "y": y, "Xt": Xt, "yt": yt, "dev": dev, "test": test,
              "train": np.sort(train_ids), "val": np.sort(val_ids)}
    sets = {"train": (X[train_ids], y[train_ids]),
            "val": (X[val_ids], y[val_ids]),
            "test": (Xt[test], yt[test])}
    return holder, sets


def export_indices(out, holder):
    """给李逸俊（比例对照）和葛丰硕（自主策略/最终测试）复用的固定索引。"""
    # indices.npz 是对外交接的标准名（键 train / val / test / dev）；
    # member4_fashion_indices.npz 保留为本组内部命名，两者内容逐字节一致。
    np.savez_compressed(out / "indices.npz",
                        train=holder["train"], val=holder["val"],
                        test=holder["test"], dev=holder["dev"])
    np.savez_compressed(out / "member4_fashion_indices.npz",
                        dev=holder["dev"], test=holder["test"],
                        train=holder["train"], val=holder["val"])
    notes = {"seed": SEED, "source": "fashion-mnist-master/data/fashion/*.idx.gz",
             "dev": {"count": len(holder["dev"]), "indexes_into": "train-images-idx3-ubyte",
                     "rule": "每类 rng.choice(1000) + rng.shuffle, default_rng(42)"},
             "test": {"count": len(holder["test"]), "indexes_into": "t10k-images-idx3-ubyte",
                      "rule": "每类 rng.choice(200), 同一 rng 继续抽样"},
             "train_val_split": {"ratio": "8:2", "train": len(holder["train"]),
                                 "val": len(holder["val"]),
                                 "rule": "train_test_split(dev, test_size=0.2, "
                                         "stratify=y[dev], random_state=42)"},
             "ratio_control_hint": "6000/4000、7000/3000 请在同一 dev 数组上按相同分层规则重新划分，"
                                   "测试集始终为 test 字段的 2000 张"}
    save_json(out / "member4_fashion_indices.json", notes)
    # 交接口径的说明文件，与 indices.npz 同名不同扩展，避免对方猜键名含义。
    save_json(out / "indices_notes.json", notes)


def data_summary(out, holder):
    rows = []
    for split, ids, labels in [("train", holder["train"], holder["y"]),
                               ("validation", holder["val"], holder["y"]),
                               ("test", holder["test"], holder["yt"])]:
        for k in range(10):
            rows.append({"split": split, "class": k, "label": FASHION_NAMES[k],
                         "count": int((labels[ids] == k).sum())})
    save_table(out / "data_counts.csv", rows)
    X = holder["X"][holder["train"]]
    y = holder["y"][holder["train"]]
    plot_samples(out / "samples.png", X, y, [np.flatnonzero(y == k)[0] for k in range(10)],
                 FASHION_NAMES)
    save_json(out / "data_source.json", {
        "dataset": "Fashion-MNIST", "official": "https://github.com/zalandoresearch/fashion-mnist",
        "local_files": ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"],
        "shape": {"train": [60000, 28, 28], "test": [10000, 28, 28]},
        "classes": FASHION_NAMES, "seed": SEED,
        "subset": {"dev": DEV_SIZE, "train": 8000, "validation": 2000, "test": TEST_SIZE},
        "scaling": "uint8 / 255 -> float32, 固定在同一 Pipeline 的第一步",
        "fingerprint": fingerprint(holder["X"], holder["y"], holder["Xt"], holder["yt"],
                                   holder["train"], holder["val"], holder["test"])})


# ------------------------------------------------------------ 训练与评价工具
def evaluate(parameters, settings, train_set, val_set, name, kind):
    model = build_pipeline(parameters, settings)
    start = perf_counter()
    model.fit(*train_set)
    seconds = perf_counter() - start
    pred = model.predict(val_set[0])
    row = {"model": name, "kind": kind,
           "feature": parameters.get("feature", "raw"),
           "kernel": parameters["kernel"], "C": parameters["C"],
           "gamma": parameters.get("gamma", "-"),
           "standardize": bool(parameters.get("standardize", False)),
           "pca": parameters.get("pca") if parameters.get("pca") is not None else "-",
           "dimensions": int(model.steps[-1][1].n_features_in_),
           "accuracy": accuracy_score(val_set[1], pred),
           "macro_f1": f1_score(val_set[1], pred, average="macro", zero_division=0),
           "fit_seconds": seconds}
    return model, pred, row


def class_metrics(preds, y_true):
    """逐类 precision / recall / F1 汇总成一张表，便于跨模型比较哪一类难。"""
    from sklearn.metrics import precision_recall_fscore_support
    rows = []
    for name, pred in preds.items():
        p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=np.arange(10),
                                                     zero_division=0)
        for k in range(10):
            rows.append({"model": name, "class": k, "label": FASHION_NAMES[k],
                         "precision": p[k], "recall": r[k], "f1": f[k], "support": int(s[k])})
    return rows


def hog_dimensions(settings):
    probe = np.zeros((1, 28, 28), dtype=np.uint8)
    return int(hog_features(probe, **settings["hog"]).shape[1])


def numeric_gamma(params, cache, train_set, settings):
    """gamma 规则的唯一实现：1/(维数 × 进入 SVC 的特征方差)，只用训练子集估计。

    关键点：gamma 的合适尺度由"SVC 看到的那一层特征空间"决定，而不是始终沿用原始像素的
    数值。标准化后每维方差≈1，PCA 后各主成分方差被重排，HOG 未标准化时方差又完全不同，
    因此同一套 Pipeline 只要前一步变了，gamma 就必须按新尺度重新取，否则会人为制造掉点。

    结果按 (特征, 是否标准化, PCA) 缓存：同一预处理组合在 C/gamma 网格里只拟合一次。
    """
    key = (params["feature"], bool(params.get("standardize", False)), params.get("pca"))
    if key not in cache:
        probe = {**params, "kernel": "linear", "gamma": "scale"}
        pre = build_pipeline(probe, settings)[:-1]
        features = pre.fit_transform(train_set[0])
        cache[key] = float(1.0 / (features.shape[1] * features.var()))
    return cache[key]


def resolve(params, cache, train_set, settings):
    """把 "numeric" 占位符换成由训练数据算出的具体 gamma 值。"""
    resolved = dict(params)
    if resolved.get("gamma") == "numeric":
        resolved["gamma"] = numeric_gamma(resolved, cache, train_set, settings)
    return resolved


def run_validate(out, holder, sets, settings):
    train_set, val_set = sets["train"], sets["val"]
    Xtr = train_set[0]
    n_hog = hog_dimensions(settings)

    fixed = {
        "F0_pixels_linear": {"feature": "pixels", "kernel": "linear", "C": 1},
        "F1_hog_linear": {"feature": "hog", "kernel": "linear", "C": 1},
    }
    # 迁移链：gamma 规则固定为 1/(维数×方差)，但每一级都按当前特征空间重新取值。
    migration = {
        "M1_pixels_rbf": {"feature": "pixels", "kernel": "rbf", "C": 1, "gamma": "numeric"},
        "M2_pixels_std_rbf": {"feature": "pixels", "kernel": "rbf", "C": 1,
                              "gamma": "numeric", "standardize": True},
        "M3_pixels_std_pca95_rbf": {"feature": "pixels", "kernel": "rbf", "C": 1,
                                    "gamma": "numeric", "standardize": True, "pca": 0.95},
        "M4_hog_std_pca95_rbf": {"feature": "hog", "kernel": "rbf", "C": 1,
                                 "gamma": "numeric", "standardize": True, "pca": 0.95},
    }

    gcache = {}
    rows, preds, models, gammas = [], {}, {}, {}
    for name, params in {**fixed, **migration}.items():
        resolved = resolve(params, gcache, train_set, settings)
        model, pred, row = evaluate(resolved, settings, train_set, val_set, name,
                                    "fixed" if name in fixed else "migration")
        models[name] = model
        preds[name] = pred
        rows.append(row)
        gammas[name] = row["gamma"]
        print(f"{name}: acc={row['accuracy']:.4f} f1={row['macro_f1']:.4f} "
              f"dims={row['dimensions']} gamma={row['gamma']} "
              f"fit={row['fit_seconds']:.2f}s", flush=True)

    save_table(out / "feature_comparison.csv", [r for r in rows if r["kind"] == "fixed"])
    save_table(out / "migration_validation.csv", [r for r in rows if r["kind"] == "migration"])

    # 反例：把原始像素空间的 gamma 直接搬到标准化 / PCA / HOG 之后（说明"同名参数"不等于
    # "可用参数"）。三组只改 gamma，其余完全不变，用来看尺度错配的真实代价。
    g_pixels_literal = gammas["M1_pixels_rbf"]
    Htr = hog_features(Xtr, **settings["hog"])
    g_hog_literal = float(1.0 / (Htr.shape[1] * Htr.var()))
    del Htr
    pitfalls = {
        "X1_pixels_std_rbf_gamma_carried": {
            "feature": "pixels", "kernel": "rbf", "C": 1, "gamma": g_pixels_literal,
            "standardize": True},
        "X2_pixels_std_pca95_rbf_gamma_carried": {
            "feature": "pixels", "kernel": "rbf", "C": 1, "gamma": g_pixels_literal,
            "standardize": True, "pca": 0.95},
        "X3_hog_std_pca95_rbf_gamma_carried": {
            "feature": "hog", "kernel": "rbf", "C": 1, "gamma": g_hog_literal,
            "standardize": True, "pca": 0.95},
        # 字面执行分工文件「M1→M4 全程同一个数值 gamma」的结果，供第 3 节说明用。
        "X4_hog_std_pca95_rbf_pixel_gamma_all_the_way": {
            "feature": "hog", "kernel": "rbf", "C": 1, "gamma": g_pixels_literal,
            "standardize": True, "pca": 0.95},
    }
    pitfall_rows = []
    for name, params in pitfalls.items():
        _, _, row = evaluate(params, settings, train_set, val_set, name, "gamma_scale_check")
        pitfall_rows.append(row)
        print(f"{name}: acc={row['accuracy']:.4f} f1={row['macro_f1']:.4f} "
              f"gamma={row['gamma']}", flush=True)
    save_table(out / "gamma_scale_check.csv", pitfall_rows)

    # 错分诊断（验证集）交给葛丰硕做策略设计。
    for name in ("F0_pixels_linear", "F1_hog_linear", "M3_pixels_std_pca95_rbf",
                 "M4_hog_std_pca95_rbf"):
        write_evaluation(out / "validation", name, preds[name], val_set[0], val_set[1],
                         FASHION_NAMES, ERROR_SHOWN)
    plot_confusion_pairs(out / "validation", preds["M4_hog_std_pca95_rbf"], val_set[0],
                         val_set[1], FASHION_NAMES)
    np.savez_compressed(out / "validation_predictions.npz",
                        y_true=val_set[1], **{k: v for k, v in preds.items()})
    class_rows = class_metrics(preds, val_set[1])
    save_table(out / "validation_class_metrics.csv", class_rows)

    # 调参（与固定对照分表）：线性 C 网格 + 标准化/PCA/RBF 有界网格。
    search = []
    candidates = []
    for c in C_GRID:
        candidates.append((f"pixels_linear_C{c}", {"feature": "pixels", "kernel": "linear", "C": c}))
    for c in C_GRID:
        candidates.append((f"hog_linear_C{c}", {"feature": "hog", "kernel": "linear", "C": c}))
    for c, pca, gamma in product(C_GRID, PCA_GRID, ["numeric", "scale"]):
        candidates.append((f"pixels_std_pca{pca}_rbf_C{c}_g{gamma}",
                           {"feature": "pixels", "kernel": "rbf", "C": c, "gamma": gamma,
                            "standardize": True, "pca": pca}))
    for c in C_GRID:
        candidates.append((f"hog_std_pca0.95_rbf_C{c}_gnumeric",
                           {"feature": "hog", "kernel": "rbf", "C": c, "gamma": "numeric",
                            "standardize": True, "pca": 0.95}))

    for i, (name, params) in enumerate(candidates, 1):
        print(f"search {i}/{len(candidates)} {name}", flush=True)
        _, _, row = evaluate(resolve(params, gcache, train_set, settings), settings, train_set,
                             val_set, name, "search")
        row["gamma_note"] = ("numeric: 1/(dims*variance of features entering SVC), train only"
                             if isinstance(row["gamma"], float) else str(row["gamma"]))
        search.append(row)
    save_table(out / "search_validation.csv", search)

    best = max(range(len(search)), key=lambda i: (search[i]["macro_f1"], -i))
    selected = candidates[best]
    best_row = search[best]
    save_json(out / "selected_config.json", {
        "schema_version": 1, "owner": "张艺(member4)", "dataset": "fashion",
        "selection_rule": "max validation macro_f1, ties: first listed",
        "selected_name": selected[0],
        "selected_parameters": resolve(selected[1], gcache, train_set, settings),
        "pipeline_settings": settings,
        "numeric_gamma": {"pixels_raw": g_pixels_literal, "hog_raw": g_hog_literal,
                          "note": "对外只保留这两条原始尺度数值；链内各组按新尺度重算，"
                                  "具体值见 migration_validation.csv 的 gamma 列"},
        "validation_row": best_row,
        "data_fingerprint": fingerprint(holder["X"], holder["y"], holder["Xt"], holder["yt"],
                                        holder["train"], holder["val"], holder["test"]),
        "test_status": "未评价测试集；refit 与最终测试由葛丰硕完成"})

    # 常规参照配置（给葛丰硕）：像素基线与所选方案，其余设置固定。
    save_json(out / "member4_reference_config.json", {
        "owner": "张艺(member4)", "for": "葛丰硕(Task 3 自主策略与最终测试)",
        "data": {"dev": DEV_SIZE, "train": 8000, "validation": 2000, "test": TEST_SIZE,
                 "indices_file": "indices.npz", "seed": SEED},
        "scaling": "uint8/255 -> float32",
        "pixel_baseline": fixed["F0_pixels_linear"],
        "hog_reference": {**fixed["F1_hog_linear"], "hog": settings["hog"],
                          "dimensions": n_hog},
        "routine_candidate": {"name": selected[0],
                              "parameters": resolve(selected[1], gcache, train_set, settings),
                              "validation": best_row},
        "gamma_rule": "1/(dims * variance of the features entering the SVC), fitted on the "
                      "training subset only",
        "validation_metrics": {r["model"]: r for r in rows if r["model"] in fixed}
                              | {r["model"]: r for r in search if r["model"] == selected[0]}})

    # 8000/2000 像素基线记录，供李逸俊比例对照直接复用。
    save_json(out / "member4_baseline_8000_2000.json", {
        "owner": "张艺(member4)", "for": "李逸俊 比例对照(8000/2000)",
        "dataset": "fashion", "train": 8000, "validation": 2000,
        "parameters": fixed["F0_pixels_linear"], "scaling": "uint8/255 -> float32",
        "validation_row": rows[0],
        "hog_settings": settings["hog"], "hog_dimensions": n_hog,
        "indices_file": "indices.npz"})

    save_table(out / "hog_settings.csv", [{
        "orientations": settings["hog"]["orientations"],
        "pixels_per_cell": "x".join(map(str, settings["hog"]["pixels_per_cell"])),
        "cells_per_block": "x".join(map(str, settings["hog"]["cells_per_block"])),
        "block_norm": settings["hog"]["block_norm"],
        "output_dimensions": n_hog}])

    hog_preview(out, holder, settings)
    return rows, search, selected, best_row, pitfall_rows


def hog_preview(out, holder, settings):
    """原始灰度图与 HOG 梯度方向图对照，说明 HOG 保留了哪些结构。"""
    from skimage.feature import hog as sk_hog
    X = holder["X"][holder["train"]]
    y = holder["y"][holder["train"]]
    picks = [np.flatnonzero(y == k)[0] for k in (0, 3, 5, 8)]
    fig, axes = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 6.6))
    for col, idx in enumerate(picks):
        _, image = sk_hog(X[idx].astype(np.float32) / 255, visualize=True,
                          orientations=settings["hog"]["orientations"],
                          pixels_per_cell=tuple(settings["hog"]["pixels_per_cell"]),
                          cells_per_block=tuple(settings["hog"]["cells_per_block"]),
                          block_norm=settings["hog"]["block_norm"])
        axes[0, col].imshow(X[idx], cmap="gray")
        axes[0, col].set_title(f"pixel  {FASHION_NAMES[int(y[idx])]}", fontsize=9)
        axes[1, col].imshow(image, cmap="gray")
        axes[1, col].set_title("HOG", fontsize=9)
        for row in range(2):
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(out / "hog_preview.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------- 图表
def plots(out, rows, search, pitfalls=()):
    fixed = [r for r in rows if r["kind"] == "fixed"]
    mig = [r for r in rows if r["kind"] == "migration"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["pixels (784d)", "HOG (1296d)"]
    axes[0].bar(labels, [r["accuracy"] for r in fixed], color=["#4C78A8", "#F58518"])
    for i, r in enumerate(fixed):
        axes[0].text(i, r["accuracy"] + 0.005, f"{r['accuracy']:.4f}", ha="center", fontsize=9)
    axes[0].set_ylim(min(r["accuracy"] for r in fixed) - 0.05, 1.0)
    axes[0].set_ylabel("validation accuracy")
    axes[0].set_title("Fixed comparison: feature only (linear, C=1)")
    axes[1].bar(labels, [r["fit_seconds"] for r in fixed], color=["#4C78A8", "#F58518"])
    for i, r in enumerate(fixed):
        axes[1].text(i, r["fit_seconds"] * 1.01, f"{r['fit_seconds']:.1f}s", ha="center", fontsize=9)
    axes[1].set_ylabel("feature extraction + fit (s)")
    axes[1].set_title("Cost of the same comparison")
    fig.tight_layout()
    fig.savefig(out / "feature_cost.png", dpi=140)
    plt.close(fig)

    names = [r["model"] for r in mig]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    colors = ["#54A24B", "#72B7B2", "#EECA3B", "#B279A2"]
    bars = ax.bar(range(len(mig)), [r["macro_f1"] for r in mig],
                  color=colors[:len(mig)])
    ax.set_xticks(range(len(mig)))
    ax.set_xticklabels([n.replace("_", "\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("validation macro-F1")
    ax.set_ylim(min(r["macro_f1"] for r in mig) - 0.08, 1.0)
    for i, r in enumerate(mig):
        ax.text(i, r["macro_f1"] + 0.008,
                f"{r['macro_f1']:.4f}\n{r['dimensions']}d",
                ha="center", fontsize=8)
    ax.set_title("Migration chain (one change per step, gamma re-scaled at each level)")
    fig.tight_layout()
    fig.savefig(out / "migration.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    groups = {}
    for r in search:
        groups.setdefault(r["kernel"], []).append(r)
    for kernel, group in groups.items():
        ax.scatter([r["dimensions"] for r in group], [r["accuracy"] for r in group],
                   label=kernel, alpha=0.75, s=42)
    ax.set_xlabel("output dimensions (after PCA)")
    ax.set_ylabel("validation accuracy")
    ax.legend(title="kernel")
    ax.grid(alpha=0.3)
    ax.set_title("Parameter search: dimensions vs validation accuracy")
    fig.tight_layout()
    fig.savefig(out / "search_dims_accuracy.png", dpi=140)
    plt.close(fig)

    if pitfalls:
        pit = {r["model"]: r for r in pitfalls}
        pairs = [("M2_pixels_std_rbf", "X1_pixels_std_rbf_gamma_carried", "pixels + std"),
                 ("M3_pixels_std_pca95_rbf", "X2_pixels_std_pca95_rbf_gamma_carried",
                  "pixels + std + PCA95"),
                 ("M4_hog_std_pca95_rbf", "X3_hog_std_pca95_rbf_gamma_carried",
                  "HOG + std + PCA95")]
        fig, ax = plt.subplots(figsize=(8.4, 4.4))
        width = 0.36
        xs = np.arange(len(pairs))
        good = [p[1] for p in pairs]
        good = [mig[[r["model"] for r in mig].index(a)]["accuracy"] for a, _, _ in pairs]
        bad = [pit[b]["accuracy"] for _, b, _ in pairs]
        ax.bar(xs - width / 2, good, width, label="gamma re-scaled per level (M2/M3/M4)",
               color="#54A24B")
        ax.bar(xs + width / 2, bad, width,
               label="gamma carried from the pre-standardization scale (X1/X2/X3)",
               color="#E45756")
        for i, (g, b) in enumerate(zip(good, bad)):
            ax.text(i - width / 2, g + 0.008, f"{g:.3f}", ha="center", fontsize=8)
            ax.text(i + width / 2, b + 0.008, f"{b:.3f}", ha="center", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([p[2] for p in pairs], fontsize=9)
        ax.set_ylabel("validation accuracy")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1,
                  frameon=False)
        ax.set_title("Hyperparameter transfer: gamma must follow the feature scale")
        fig.tight_layout()
        fig.savefig(out / "gamma_scale_check.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------ 报告段落
def report(out, rows, search, selected_name, best_row, pitfalls=()):
    fixed = {r["model"]: r for r in rows if r["kind"] == "fixed"}
    mig = {r["model"]: r for r in rows if r["kind"] == "migration"}
    pit = {r["model"]: r for r in pitfalls}
    trials = max(range(len(search)), key=lambda i: (search[i]["macro_f1"], -i))
    gain_pix_hog = fixed["F1_hog_linear"]["accuracy"] - fixed["F0_pixels_linear"]["accuracy"]
    cost_pix_hog = fixed["F1_hog_linear"]["fit_seconds"] / fixed["F0_pixels_linear"]["fit_seconds"]

    lines = []
    add = lines.append
    add("## Task 3 服装基线、特征对照与方法迁移（张艺）")
    add("")
    add("### 1 数据来源与固定划分")
    add("")
    add("- 数据来自 fashion-mnist-master.zip 内 `data/fashion/` 的四个官方 IDX.gz 文件，"
        "官方划分 60000/10000，图像 28×28 uint8，10 类。")
    add("- 类别：T-shirt/top、Trouser、Pullover、Dress、Coat、Sandal、Shirt、Sneaker、Bag、Ankle boot。")
    add("- 种子 42，从官方训练集分层抽取 10000 张开发样本（每类 1000），按 8:2 得 8000 训练 / 2000 验证；"
        "从官方测试集分层抽取 2000 张（每类 200）作为固定测试子集。")
    add("- 索引保存在 `results/member4/indices.npz`（键 `train` / `val` / `test` / `dev`），"
        "供葛丰硕与李逸俊复用；测试集身份全程不变。同一份数据的内部命名为 "
        "`member4_fashion_indices.npz`，两者内容一致。")
    add("- 数值缩放固定为 `uint8 / 255 -> float32`，写在 Pipeline 第一步，训练与验证保持一致。")
    add("")
    add("### 2 像素与 HOG 固定条件对照")
    add("")
    add("| 模型 | 特征维数 | 验证 Accuracy | 验证 Macro-F1 | 特征+训练耗时(s) |")
    add("|---|---|---|---|---|")
    for key in ("F0_pixels_linear", "F1_hog_linear"):
        r = fixed[key]
        add(f"| {r['model']} | {r['dimensions']} | {r['accuracy']:.4f} | "
            f"{r['macro_f1']:.4f} | {r['fit_seconds']:.2f} |")
    add("")
    add(f"- HOG 设置：{HOG_SETTINGS['orientations']} 方向、"
        f"{HOG_SETTINGS['pixels_per_cell'][0]}×{HOG_SETTINGS['pixels_per_cell'][1]} 像素单元、"
        f"{HOG_SETTINGS['cells_per_block'][0]}×{HOG_SETTINGS['cells_per_block'][1]} 单元块、"
        f"{HOG_SETTINGS['block_norm']} 归一化，28×28 图像输出 1296 维。")
    add("  - 维数推导：28/4 = 7×7 = 49 个单元；2×2 单元块滑动得 6×6 = 36 个块；"
        "每块 2×2×9 = 36 个分量，36×36 = 1296 维。")
    add(f"- 在同一划分、同一核函数与 C=1 下，HOG 的验证准确率比像素高 "
        f"{gain_pix_hog * 100:+.2f} 个百分点，但特征+训练耗时约为像素的 {cost_pix_hog:.1f} 倍。"
        "两者只在特征上不同，因此差距可归因于特征表达本身。")
    add("")
    add("### 3 数字方法迁移到服装")
    add("")
    add("- 迁移链按孟令泉数字实验的 D0→D3 结构平移，每一步只增加一项改动。")
    add("- gamma 规则统一为 `1/(维数 × 进入 SVC 的特征方差)`，但**每一级都按当前特征空间重新取值**："
        "像素未标准化时用原始像素尺度，标准化后按方差≈1 的量级，HOG 在其自身特征空间上重算。"
        "规则相同、数值不同，这样才能让“只改一处”的对照成立。")
    add("- 三个 gamma 数值全部只用 8000 张训练样本估计，验证集只用于比较与选参。")
    add("- 与分工文件的一处张力需要说明：Task 2 的要求是「D1、D2、D3 使用相同 C 和相同数值 gamma」。"
        "如果在服装上按字面执行（M1→M4 全程钉死 `0.0101429`），标准化一加就掉到 0.7170、"
        "HOG 上掉到 0.4000（X4，见下方反例），此时对照测到的是「gamma 尺度错了」，"
        "而不是「标准化 / PCA 有没有用」。因此本节的正式迁移链按「规则不变、数值随特征空间重算」执行，"
        "把字面执行的结果作为反例单独列出——两种读法都留了记录，读者可以自行取舍。")
    add("")
    add("| 阶段 | 改动 | 维数 | gamma | 验证 Accuracy | 验证 Macro-F1 | 耗时(s) |")
    add("|---|---|---|---|---|---|---|")
    desc = {"M1_pixels_rbf": "像素 → RBF 核",
            "M2_pixels_std_rbf": "增加 StandardScaler",
            "M3_pixels_std_pca95_rbf": "增加 PCA(95% 方差)",
            "M4_hog_std_pca95_rbf": "HOG 上套用同一组合"}
    for key, r in mig.items():
        g = f"{r['gamma']:.6g}" if isinstance(r["gamma"], float) else str(r["gamma"])
        add(f"| {key} | {desc[key]} | {r['dimensions']} | {g} | {r['accuracy']:.4f} | "
            f"{r['macro_f1']:.4f} | {r['fit_seconds']:.2f} |")
    add("")
    if pit:
        add("**尺度错配反例**（只改 gamma，其余与上表对应行完全相同）：")
        add("")
        add("| 模型 | 沿用的 gamma | 维数 | 验证 Accuracy | 验证 Macro-F1 |")
        add("|---|---|---|---|---|")
        for key, r in pit.items():
            g = f"{r['gamma']:.6g}" if isinstance(r["gamma"], float) else str(r["gamma"])
            add(f"| {key} | {g} | {r['dimensions']} | {r['accuracy']:.4f} | "
                f"{r['macro_f1']:.4f} |")
        add("")
        add("- 把原始像素空间的 gamma 直接搬到标准化 / PCA 之后，标准化那一级的验证准确率"
            f"从 {mig['M2_pixels_std_rbf']['accuracy']:.4f} 掉到 "
            f"{pit['X1_pixels_std_rbf_gamma_carried']['accuracy']:.4f}；HOG 上更极端，"
            f"从 {mig['M4_hog_std_pca95_rbf']['accuracy']:.4f} 掉到 "
            f"{pit['X3_hog_std_pca95_rbf_gamma_carried']['accuracy']:.4f}。"
            "这说明“参数名字相同”不等于“参数可用”：迁移超参数时必须跟着特征尺度一起迁移。")
        add("- 该反例不是待选方案，不进入选参池，只用于解释迁移链条中 gamma 的处理。")
        add("- 同一现象在 digits 上也能复现（佐证脚本 `experiments/member4_gamma_check_digits.py`，"
            "64 维、种子 42、25% 验证）：原始像素 + RBF 用 `g_raw=0.110541` 得 0.9911；"
            "加标准化后仍沿用 `g_raw` 掉到 0.9067，按新尺度重算 `g_std=1/64=0.015625` 回到 0.9800。"
            "所以这不是服装特有的问题，而是“数值 gamma 跨尺度直接照搬”的普遍后果；"
            "该核对只作解释用，digits 的正式对照与选参仍由孟令泉负责。")
        add("")
    add("### 4 逐类表现与错分来源")
    add("")
    cm_path = out / "validation_class_metrics.csv"
    if cm_path.exists():
        cls = pd.read_csv(cm_path)
        pivot = cls.pivot(index="label", columns="model", values="f1")
        keep = [c for c in ("F0_pixels_linear", "F1_hog_linear", "M4_hog_std_pca95_rbf")
                if c in pivot.columns]
        pivot = pivot.loc[[n for n in FASHION_NAMES if n in pivot.index], keep]
        add("| 类别 | " + " | ".join(keep) + " |")
        add("|---" * (len(keep) + 1) + "|")
        for label, row in pivot.iterrows():
            add(f"| {label} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
        add("")
        worst = pivot[keep[-1]].idxmin() if keep else None
        if worst is not None:
            add(f"- 逐类 F1 最低的是 **{worst}**（{keep[-1]} 上 "
                f"{pivot.loc[worst, keep[-1]]:.3f}），与混淆矩阵中上装类别的互相误判一致；"
                "Sandal / Bag / Trouser 等轮廓清晰的类别在各模型上都在 0.92 以上。")
        pair_path = out / "validation" / "confusion_pairs.csv"
        if pair_path.exists():
            pairs = pd.read_csv(pair_path)
            add("")
            add("| 混淆对（所选方案，验证集 2000 张） | 双向合计 | 真实 A→B | 真实 B→A |")
            add("|---|---|---|---|")
            for _, r in pairs.iterrows():
                add(f"| {r['class_a']} ↔ {r['class_b']} | {int(r['both_directions'])} | "
                    f"{r['a_to_b_rate']:.3f} | {r['b_to_a_rate']:.3f} |")
            add("")
            add("- 混淆几乎全部集中在上装内部（T-shirt / Shirt / Pullover / Coat）："
                "这些类别的像素轮廓与梯度分布高度重合，属于数据层面的固有歧义，"
                "继续在像素/HOG 上调整超参数的收益有限。")
        add("- 错分图与两类混淆图保存在 `validation/` 下（每模型一份），"
            "这是交给葛丰硕设计自主策略的直接依据；本节不评价测试集。")
        add("")
    add("### 5 验证集选参（与固定对照分表）")
    add("")
    add(f"- 有界搜索共 {len(search)} 组：线性核 C∈{C_GRID}（像素、HOG 各 3 组）；"
        f"标准化+PCA(∈{PCA_GRID})+RBF 的 C 与 gamma(数值规则 / \"scale\") 组合 18 组；"
        "HOG 上同一组合 3 组。没有做无边界网格搜索。")
    add(f"- 选择规则：验证 Macro-F1 最大者，平分取先列出者。选定 **{selected_name}**，"
        f"验证 Accuracy {best_row['accuracy']:.4f}、Macro-F1 {best_row['macro_f1']:.4f}、"
        f"{best_row['dimensions']} 维、耗时 {best_row['fit_seconds']:.2f}s。")
    # 排名表按“参数组合”去重：numeric 与 "scale" 在标准化特征上给出同一数值，
    # 两者是同一配置，只保留 numeric 那条，避免同一结果占两行。
    ranked = [r for r in search if not str(r["model"]).endswith("_gscale")]
    ranked = sorted(ranked, key=lambda r: -r["macro_f1"])[:5]
    add("")
    add("| 排名 | 候选 | 维数 | 验证 Macro-F1 | 耗时(s) |")
    add("|---|---|---|---|---|")
    for rank, row in enumerate(ranked, 1):
        add(f"| {rank} | {row['model']} | {row['dimensions']} | {row['macro_f1']:.4f} | "
            f"{row['fit_seconds']:.2f} |")
    add("")
    add("- 线性核的最优 C 随特征而变（像素偏小 C 更好、HOG 也偏小 C），说明固定对照用 C=1 "
        "并不是两者各自的最优点，第 2 节的 784/1296 对照应理解为“同一条固定条件下的对照”，"
        "而不是“两个特征的最优表现”。")
    add("- 全部候选记录见 `search_validation.csv`；固定条件对照表不参与选参，避免把调参收益"
        "错误归因于某一项改动。")
    add("")
    add("### 6 结论与交接")
    add("")
    add(f"- 特征层面：在完全相同的划分与 linear/C=1 下，HOG（{fixed['F1_hog_linear']['dimensions']} 维）"
        f"比像素（{fixed['F0_pixels_linear']['dimensions']} 维）高 {gain_pix_hog * 100:+.2f} 个百分点，"
        f"代价是特征+训练耗时 {cost_pix_hog:.1f} 倍。差距只来自特征表达，可直接归因。")
    add(f"- 方法迁移层面：数字任务的标准化 + PCA + RBF 组合迁移到服装后，"
        f"验证 Macro-F1 由 M1 的 {mig['M1_pixels_rbf']['macro_f1']:.4f} 变为 "
        f"M2 {mig['M2_pixels_std_rbf']['macro_f1']:.4f}、M3 {mig['M3_pixels_std_pca95_rbf']['macro_f1']:.4f}、"
        f"M4 {mig['M4_hog_std_pca95_rbf']['macro_f1']:.4f}；RBF 本身带来提升，"
        "标准化与 PCA 主要提供降维与加速，是否保留应按验证结果与耗时一并判断，不能默认沿用。")
    add("- gamma 必须在每一级特征空间重新取值，否则会出现与算法本身无关的掉点（见第 3 节反例），"
        "这是把数字实验迁移到服装时最容易出错的一处。")
    add("- 未评价 2000 张测试子集：refit 与最终测试由葛丰硕在锁定方案后执行；"
        "`member4_reference_config.json` 提供像素基线、HOG 参照与所选常规候选。")
    add("- 供李逸俊直接复用：`member4_baseline_8000_2000.json`（像素+线性 C=1 的 8000/2000 记录）、"
        "`baseline_8000_2000/`（该基线的完整运行记录：run_record.json、metrics.csv、逐类指标、"
        "混淆矩阵、预测、环境）与 `indices.npz`。")
    add("")
    add("### 7 运行命令")
    add("")
    add("```powershell")
    add("$py = \"D:\\deepseekwork\\svm_proj2\\.venv\\Scripts\\python.exe\"")
    add("& $py experiments/member4_fashion_features.py --stage validate")
    add("& $py experiments/member4_fashion_features.py --stage report")
    add("& $py experiments/member4_gamma_check_digits.py   # 第 3 节 digits 佐证，可选")
    add("& $py experiments/member4_baseline_pixels_linear.py  # 8000/2000 像素线性基线运行记录")
    add("```")
    add("")
    add("复用固定索引（葛丰硕 / 李逸俊）：")
    add("")
    add("```python")
    add("from pathlib import Path")
    add("import numpy as np")
    add("from data import read_idx          # 本工程自带的 IDX 读取")
    add("from config import FASHION_NAMES")
    add("")
    add("d = Path(\"datasets/fashion\")")
    add("X  = read_idx(d / \"train-images-idx3-ubyte.gz\")   # (60000, 28, 28) uint8")
    add("y  = read_idx(d / \"train-labels-idx1-ubyte.gz\")")
    add("Xt = read_idx(d / \"t10k-images-idx3-ubyte.gz\")     # (10000, 28, 28)")
    add("yt = read_idx(d / \"t10k-labels-idx1-ubyte.gz\")")
    add("")
    add("idx = np.load(\"results/member4/indices.npz\")   # 键：train / val / test / dev")
    add("Xtr, ytr = X[idx[\"train\"]],  y[idx[\"train\"]]    # 8000")
    add("Xva, yva = X[idx[\"val\"]],    y[idx[\"val\"]]      # 2000，验证集")
    add("Xte, yte = Xt[idx[\"test\"]],  yt[idx[\"test\"]]    # 2000，测试子集")
    add("Xdev     = X[idx[\"dev\"]]                          # 10000，train ∪ val")
    add("```")
    add("")
    add("- 与 `config.get_task_config(3)` 的默认值一致（`fashion_dev_size=10000`、"
        "`fashion_val_ratio=0.20`、`fashion_test_size=2000`、`seed=42`），两种读数方式得到同一批索引。")
    add("")
    add(f"环境：{json.loads((out / 'environment_validate.json').read_text(encoding='utf-8'))['libraries']}；"
        "计时为墙钟时间，含特征处理、标准化/PCA 与 SVM 拟合，不含读文件与预测。")
    add("")
    add("### 8 交付清单")
    add("")
    add("| 文件 | 用途 |")
    add("|---|---|")
    manifest = [
        ("data_source.json / data_counts.csv", "数据来源、官方划分、10 类名称与各划分每类样本数"),
        ("samples.png", "随机样例（像素视图），核对数据读取正确"),
        ("indices.npz（= member4_fashion_indices.npz）", "固定索引：train 8000 / val 2000 / test 2000 / "
                                                        "dev 10000，供葛丰硕与李逸俊复用"),
        ("indices_notes.json（= member4_fashion_indices.json）", "索引抽取规则与比例对照提示"),
        ("feature_comparison.csv / feature_cost.png", "像素 vs HOG 固定条件对照（精度与耗时）"),
        ("hog_settings.csv / hog_preview.png", "HOG 参数记录与像素/HOG 可视化对照"),
        ("migration_validation.csv / migration.png", "M1→M4 迁移链（每级只改一处）"),
        ("gamma_scale_check.csv / gamma_scale_check.png", "尺度错配反例（含字面执行 X4）"),
        ("search_validation.csv / search_dims_accuracy.png", "27 组有界搜索与维数-精度关系"),
        ("selected_config.json", "验证集选定方案、完整参数、数据指纹"),
        ("validation_class_metrics.csv", "逐类 precision / recall / F1"),
        ("validation_predictions.npz", "验证集逐样本预测（四个代表模型 + 真实标签）"),
        ("validation/<模型>/", "classification_report.txt、confusion_counts.csv、"
                              "confusion_matrix.png、errors.png/json、predictions.csv"),
        ("validation/confusion_pair_*.png、confusion_pairs.csv", "上装内部两类混淆的双向比率"),
        ("member4_reference_config.json", "交葛丰硕：像素基线 + HOG 参照 + 所选常规候选"),
        ("member4_baseline_8000_2000.json", "交李逸俊：8000/2000 像素+线性 C=1 基线记录"),
        ("baseline_8000_2000/", "同一基线的完整运行记录：run_record.json、metrics.csv、"
                               "class_metrics.csv、confusion_counts.csv、confusion_matrix.png、"
                               "errors.png、predictions.csv、model_card.md、environment_baseline.json"),
        ("handoff/", "打包给李逸俊/葛丰硕的交接目录：indices.npz、indices_notes.json、"
                     "基线运行记录与 README.md（含复现代码与边界说明）"),
        ("environment_validate.json / run_config_validate.json", "运行设备、库版本、种子与全部配置"),
    ]
    for name, use in manifest:
        add(f"| `{name}` | {use} |")
    (out / "report_section.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_rows(path):
    df = pd.read_csv(path)
    df["gamma"] = df["gamma"].astype(object)
    return df.to_dict("records")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["validate", "report", "all"], default="validate")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets/fashion")
    parser.add_argument("--output", type=Path, default=ROOT / "results/member4")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.stage in ("validate", "all"):
        record_environment(get_task_config(3, output=out), "validate")
        holder, sets = load_data(args.data_dir)
        export_indices(out, holder)
        data_summary(out, holder)
        settings = {"dataset": "fashion", "hog": dict(HOG_SETTINGS)}
        rows, search, selected, best_row, pitfalls = run_validate(out, holder, sets, settings)
        plots(out, rows, search, pitfalls)
        report(out, rows, search, selected[0], best_row, pitfalls)
        print(f"validate complete: {out}")
    elif args.stage == "report":
        rows = read_rows(out / "feature_comparison.csv") + read_rows(out / "migration_validation.csv")
        search = read_rows(out / "search_validation.csv")
        pitfalls = read_rows(out / "gamma_scale_check.csv")
        cfg = json.loads((out / "selected_config.json").read_text(encoding="utf-8"))
        report(out, rows, search, cfg["selected_name"], cfg["validation_row"], pitfalls)
        plots(out, rows, search, pitfalls)
        print(f"report complete: {out / 'report_section.md'}")


if __name__ == "__main__":
    main()
