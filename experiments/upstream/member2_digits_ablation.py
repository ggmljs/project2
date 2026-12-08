"""孟令泉负责的 Task 2 数字常规对照与验证集选参。

只使用训练集拟合预处理和模型，只使用验证集比较与选参。
本脚本不评价测试集，也不执行最终重训或数字自主策略。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import C_VALUES, GAMMA_VALUES, PCA_VALUES  # noqa: E402
from model import build_pipeline  # noqa: E402
from utils import file_digest, fingerprint, save_json, save_table  # noqa: E402


def load_shared_indices(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少共享索引：{path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"train", "val", "test"}
        if not required.issubset(archive.files):
            raise ValueError(f"共享索引缺少键：{sorted(required - set(archive.files))}")
        indices = {
            key: archive[key].astype(np.int64, copy=True)
            for key in ("train", "val", "test")
        }

    for split, values in indices.items():
        if values.ndim != 1 or len(np.unique(values)) != len(values):
            raise ValueError(f"{split} 必须是一维且无重复的索引")
    all_indices = np.concatenate(list(indices.values()))
    if not np.array_equal(np.sort(all_indices), np.arange(1797)):
        raise ValueError("共享索引必须无重无漏地覆盖 0..1796")
    return indices


def numeric_train_gamma(X_train: np.ndarray) -> float:
    variance = float(np.var(X_train))
    if variance <= 0:
        raise ValueError("训练特征方差必须大于 0")
    return 1.0 / (X_train.shape[1] * variance)


def parameters(kernel: str, C: float, gamma=None, standardize=False, pca=None) -> dict:
    result = {"kernel": kernel, "C": C}
    if gamma is not None:
        result["gamma"] = gamma
    if standardize:
        result["standardize"] = True
    if pca is not None:
        result["pca"] = pca
    return result


def fit_and_validate(
    name: str,
    params: dict,
    train,
    validation,
) -> tuple[dict, np.ndarray, object]:
    model = build_pipeline(params, {"dataset": "digits", "hog": {}})
    started = perf_counter()
    model.fit(*train)
    fit_seconds = perf_counter() - started
    prediction = model.predict(validation[0])
    row = {
        "model": name,
        "kernel": params["kernel"],
        "C": float(params["C"]),
        "gamma": params.get("gamma") if params["kernel"] == "rbf" else None,
        "standardize": bool(params.get("standardize", False)),
        "pca": params.get("pca"),
        "dimensions": int(model.steps[-1][1].n_features_in_),
        "accuracy": float(accuracy_score(validation[1], prediction)),
        "macro_f1": float(f1_score(
            validation[1], prediction, average="macro", zero_division=0
        )),
        "feature_processing_and_fit_seconds": float(fit_seconds),
        "parameters_json": json.dumps(params, sort_keys=True),
    }
    return row, prediction, model


def build_ablation(gamma: float) -> dict[str, dict]:
    rbf = parameters("rbf", 1, gamma)
    return {
        "D0": parameters("linear", 1),
        "D1": rbf,
        "D2": {**rbf, "standardize": True},
        "D3": {**rbf, "standardize": True, "pca": 0.95},
    }


def build_search_candidates() -> list[tuple[str, dict]]:
    candidates = []
    for C in C_VALUES:
        candidates.append((f"linear_C{C:g}", parameters("linear", C)))
    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            name = f"raw_rbf_C{C:g}_gamma_{gamma}"
            candidates.append((name, parameters("rbf", C, gamma)))
    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            for pca in PCA_VALUES:
                pca_text = "none" if pca is None else f"{pca:.2f}"
                name = f"std_pca_{pca_text}_rbf_C{C:g}_gamma_{gamma}"
                candidates.append((
                    name,
                    parameters("rbf", C, gamma, standardize=True, pca=pca),
                ))
    return candidates


def plot_ablation(rows: list[dict], output: Path) -> None:
    frame = pd.DataFrame(rows)
    x = np.arange(len(frame))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(x - width / 2, frame["accuracy"], width, color="#4c4c4c",
                label="Accuracy")
    axes[0].bar(x + width / 2, frame["macro_f1"], width, color="#bdbdbd",
                label="Macro-F1")
    axes[0].set_xticks(x, frame["model"])
    axes[0].set_ylim(0.85, 1.01)
    axes[0].set_ylabel("Validation score")
    axes[0].set_title("Precision")
    axes[0].legend(frameon=False)

    axes[1].bar(x, frame["feature_processing_and_fit_seconds"], color="#777777")
    axes[1].set_xticks(x, frame["model"])
    axes[1].set_ylabel("Time (s)")
    axes[1].set_title("Feature processing + training")

    for ax in axes:
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "ablation_metrics_cost.png", dpi=150)
    plt.close(fig)


def save_selected_diagnostics(
    output: Path,
    model_name: str,
    prediction: np.ndarray,
    validation,
    validation_indices: np.ndarray,
    X_images: np.ndarray,
) -> None:
    y_true = validation[1]
    counts = confusion_matrix(y_true, prediction, labels=np.arange(10))
    pd.DataFrame(
        counts,
        index=[str(i) for i in range(10)],
        columns=[str(i) for i in range(10)],
    ).to_csv(output / "selected_confusion_counts.csv", encoding="utf-8-sig")

    wrong = np.flatnonzero(y_true != prediction)
    save_json(
        output / "selected_errors.json",
        {
            "model": model_name,
            "error_count": int(len(wrong)),
            "items": [
                {
                    "validation_position": int(i),
                    "dataset_index": int(validation_indices[i]),
                    "true": int(y_true[i]),
                    "predicted": int(prediction[i]),
                }
                for i in wrong
            ],
        },
    )

    if not len(wrong):
        return
    shown = wrong[:8]
    cols = min(4, len(shown))
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.7),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, position in zip(axes.flat, shown):
        ax.imshow(X_images[int(validation_indices[position])],
                  cmap="gray", interpolation="nearest")
        ax.set_title(
            f"index {int(validation_indices[position])}\n"
            f"true {int(y_true[position])}, pred {int(prediction[position])}",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output / "selected_errors.png", dpi=150)
    plt.close(fig)


def write_handoff(
    output: Path,
    config: dict,
    selected_model,
    y_validation: np.ndarray,
    validation_indices: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    handoff = output / "handoff"
    handoff.mkdir(parents=True, exist_ok=True)
    save_json(handoff / "selected_config.json", config)
    joblib.dump(selected_model, handoff / "validation_reference_model.model")
    np.savez_compressed(
        handoff / "validation_predictions.npz",
        y_validation=y_validation,
        validation_indices=validation_indices,
        **predictions,
    )
    (handoff / "README.md").write_text(
        "# 孟令泉 Task 2 交接说明\n\n"
        "接收人：王子天（自主策略与最终测试）、张艺（数字方法迁移）。\n\n"
        "## 文件\n\n"
        "- `selected_config.json`：固定对照参数、搜索范围、所选常规模型和验证指标。\n"
        "- `validation_reference_model.model`：所选常规模型。只在 1077 张训练样本上拟合，"
        "用于复现验证结果，不是最终训练加验证重训模型。\n"
        "- `validation_predictions.npz`：验证标签、原始数据索引、D0-D3 预测及全部搜索候选预测。\n"
        "- `transfer_to_member4.md`：给张艺的标准化、PCA 和 gamma 迁移说明。\n\n"
        "## 王子天使用方式\n\n"
        "先用 `datasets/digits_indices.npz` 的 `train` 和 `val` 对齐样本。"
        "验证预测可直接从 NPZ 读取；模型也可用 joblib 加载。"
        "自主策略必须继续使用同一验证集比较。锁定方案后，再由王子天合并 train+val "
        "重训并评价 test。本节没有使用测试集。\n\n"
        "## 张艺使用方式\n\n"
        "迁移时保留 D0-D3 的逐步对照结构。数字固定对照使用同一个数值 gamma；"
        "迁移到像素、标准化输出、PCA 输出或 HOG 后，gamma 必须按当前进入 SVC 的特征尺度重新估计。\n",
        encoding="utf-8",
    )
    (handoff / "transfer_to_member4.md").write_text(
        "# 数字方法迁移说明\n\n"
        "建议沿用四步结构：原始特征+Linear；原始特征+RBF；加 StandardScaler；"
        "再加 PCA。固定对照保持同一数值 gamma，参数搜索则可在当前特征空间使用 "
        "`gamma='scale'`，并把搜索表与固定对照表分开。\n\n"
        "迁移到服装像素或 HOG 时，应按 `1/(进入 SVC 的特征维数×训练特征方差)` "
        "重新计算 gamma。标准化或 PCA 会改变输入尺度，不能直接沿用数字像素空间的数值。\n",
        encoding="utf-8",
    )


def run(indices_path: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    X, y = load_digits(return_X_y=True)
    X_images = X.reshape(-1, 8, 8)
    indices = load_shared_indices(indices_path)
    train_indices, validation_indices = indices["train"], indices["val"]

    # 测试索引只用于完整性检查，以下没有构造测试特征或标签。
    train = (X[train_indices], y[train_indices])
    validation = (X[validation_indices], y[validation_indices])
    gamma = numeric_train_gamma(train[0])

    ablation_rows = []
    ablation_predictions = {}
    for name, params in build_ablation(gamma).items():
        row, prediction, _ = fit_and_validate(name, params, train, validation)
        ablation_rows.append(row)
        ablation_predictions[name] = prediction
    save_table(output / "ablation_validation.csv", ablation_rows)
    save_table(output / "ablation_deltas.csv", [
        {
            "change": f"{before['model']}->{after['model']}",
            "delta_accuracy": after["accuracy"] - before["accuracy"],
            "delta_macro_f1": after["macro_f1"] - before["macro_f1"],
            "delta_seconds": (
                after["feature_processing_and_fit_seconds"]
                - before["feature_processing_and_fit_seconds"]
            ),
            "delta_dimensions": after["dimensions"] - before["dimensions"],
        }
        for before, after in zip(ablation_rows, ablation_rows[1:])
    ])
    plot_ablation(ablation_rows, output)

    search_rows = []
    search_predictions = {}
    for name, params in build_search_candidates():
        row, prediction, _ = fit_and_validate(name, params, train, validation)
        search_rows.append(row)
        search_predictions[name] = prediction
    save_table(output / "search_validation.csv", search_rows)

    # 按约定只比较验证 Macro-F1；并列时 max 保留最先列出的候选。
    winner = max(range(len(search_rows)),
                 key=lambda position: search_rows[position]["macro_f1"])
    selected_row = search_rows[winner]
    selected_params = json.loads(selected_row["parameters_json"])
    _, selected_prediction, selected_model = fit_and_validate(
        "selected_regular_model", selected_params, train, validation
    )
    np.testing.assert_array_equal(
        selected_prediction, search_predictions[selected_row["model"]]
    )

    prediction_table = pd.DataFrame({
        "validation_position": np.arange(len(validation_indices)),
        "dataset_index": validation_indices,
        "true": validation[1],
        **{f"pred_{name}": prediction for name, prediction in ablation_predictions.items()},
        "pred_selected": selected_prediction,
    })
    prediction_table.to_csv(output / "validation_predictions.csv",
                            index=False, encoding="utf-8-sig")
    save_selected_diagnostics(
        output,
        selected_row["model"],
        selected_prediction,
        validation,
        validation_indices,
        X_images,
    )

    all_predictions = {**ablation_predictions, **search_predictions}
    config = {
        "schema_version": 1,
        "owner": "孟令泉",
        "task": "Task 2 数字常规改进与参数选择",
        "report_scope": "当前分工完成说明，不是小组最终报告",
        "data": {
            "source": "sklearn.datasets.load_digits",
            "total": int(len(y)),
            "shape": [8, 8],
            "index_file": "datasets/digits_indices.npz",
            "index_sha256": file_digest(indices_path),
            "data_fingerprint": fingerprint(X, y),
            "sizes": {
                "train": int(len(indices["train"])),
                "validation": int(len(indices["val"])),
                "test": int(len(indices["test"])),
            },
            "fixed_numeric_gamma": gamma,
            "gamma_scope": "computed from 1077 training samples only",
        },
        "fixed_ablation": {
            "models": {
                row["model"]: json.loads(row["parameters_json"])
                for row in ablation_rows
            },
            "gamma_policy": (
                "D1-D3 use the same numeric gamma computed in the raw pixel space"
            ),
        },
        "search": {
            "candidate_count": len(search_rows),
            "C_values": C_VALUES,
            "gamma_values": GAMMA_VALUES,
            "pca_variance_values": PCA_VALUES,
            "selection_rule": "maximum validation Macro-F1; first candidate wins ties",
        },
        "selected": {
            "name": selected_row["model"],
            "parameters": selected_params,
            "dimensions": int(selected_row["dimensions"]),
            "validation_accuracy": selected_row["accuracy"],
            "validation_macro_f1": selected_row["macro_f1"],
            "feature_processing_and_fit_seconds":
                selected_row["feature_processing_and_fit_seconds"],
            "model_file": "validation_reference_model.model",
            "model_scope": "fitted on train only; not the final refit model",
        },
        "test_evaluated": False,
    }
    write_handoff(
        output,
        config,
        selected_model,
        validation[1],
        validation_indices,
        all_predictions,
    )

    counts = {
        "train": np.bincount(y[train_indices], minlength=10).tolist(),
        "validation": np.bincount(y[validation_indices], minlength=10).tolist(),
    }
    save_json(output / "data_counts.json", counts)
    save_json(
        output / "environment_validate.json",
        {
            "time": datetime.now().astimezone().isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "timing": (
                "perf_counter around Pipeline.fit; includes preprocessing and SVC "
                "training, excludes prediction and file I/O"
            ),
        },
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indices",
        type=Path,
        default=ROOT / "datasets" / "digits_indices.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "member2",
    )
    args = parser.parse_args(argv)
    run(args.indices.resolve(), args.output.resolve())
    print(f"完成：{args.output.resolve()}")


if __name__ == "__main__":
    main()
