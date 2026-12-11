"""Complete, validation-led experiments for all five members."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from config import get_task_config
from data import load_dataset
from model import build_pipeline
from train import validation_candidate, freeze_selection, refit_final_models
from test import evaluate_test
from utils import save_json, read_json, save_table, file_digest, record_environment, metric_row, json_digest
from visualize import data_summary, write_evaluation


def task_config(task, output, data_dir=None):
    return get_task_config(task, output=Path(output) / f"task{task}", data_dir=data_dir)


def settings(cfg):
    return {"dataset": cfg.dataset, "hog": cfg.hog}


def diagnostics(cfg, data, pred, name):
    write_evaluation(cfg.output, name, pred, *data.validation, data.names, cfg.error_count)
    indices = np.load(cfg.output / "indices.npz", allow_pickle=False)["val"]
    path = cfg.output / name / "predictions.csv"
    frame = pd.read_csv(path)
    frame.insert(1, "dataset_index", indices)
    frame.insert(2, "source", "official_train" if cfg.dataset == "fashion" else "sklearn_digits")
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def choose_pairs(y, pred):
    cm = confusion_matrix(y, pred, labels=np.arange(10))
    pairs = sorted(((int(cm[a, b] + cm[b, a]), a, b)
                    for a in range(10) for b in range(a + 1, 10)), reverse=True)
    return [[a, b] for _, a, b in pairs[:2]]


def pair_rows(y, pred, pairs, names, model):
    cm = confusion_matrix(y, pred, labels=np.arange(10))
    return [{"model": model, "class_a_id": a, "class_b_id": b,
             "class_a": names[a], "class_b": names[b],
             "a_to_b": int(cm[a, b]), "b_to_a": int(cm[b, a]),
             "both_directions": int(cm[a, b] + cm[b, a]),
             "a_to_b_rate": float(cm[a, b] / max(1, cm[a].sum())),
             "b_to_a_rate": float(cm[b, a] / max(1, cm[b].sum()))}
            for a, b in pairs]


def validate(cfg):
    if (cfg.output / "test_manifest.json").exists():
        raise ValueError("本目录已测试；请使用新的 --output 重现实验，禁止覆盖测试后重新选参")
    record_environment(cfg, "validate")
    data = load_dataset(cfg)
    data_summary(cfg.output, [data.train, data.validation, data.test], data.names)
    candidates, rows, predictions = [], [], {}

    def run(name, parameters, group):
        model, pred, row = validation_candidate(parameters, settings(cfg), data.train,
                                                data.validation, name)
        row["group"] = group
        row["n_train"] = len(data.train[1]) * (5 if parameters.get("augment") else 1)
        rows.append(row)
        candidates.append(dict(parameters))
        predictions[name] = pred
        print(f"Task {cfg.task} {name}: acc={row['accuracy']:.4f} F1={row['macro_f1']:.4f} "
              f"time={row['fit_seconds']:.2f}s", flush=True)
        return model, row, len(rows) - 1

    baseline = {"kernel": "linear", "C": 1}
    if cfg.dataset == "fashion":
        baseline["feature"] = "pixels"
    _, baseline_row, _ = run("baseline", baseline, "baseline")
    diagnostics(cfg, data, predictions["baseline"], "baseline_validation")
    if cfg.task == 1:
        save_table(cfg.output / "validation.csv", [baseline_row])
        save_json(cfg.output / "baseline_config.json", {"model": baseline, "data_fingerprint": data.signature})
        return

    if cfg.task == 2:
        X = data.train[0]
        g = float(1 / (X.shape[1] * X.var()))
        d1 = {"kernel": "rbf", "C": 1, "gamma": g}
        for name, params in [("D1_rbf", d1), ("D2_standardized", {**d1, "standardize": True}),
                             ("D3_pca95", {**d1, "standardize": True, "pca": .95})]:
            run(name, params, "fixed_ablation")
        save_table(cfg.output / "ablation_validation.csv", rows[:4])
        for c in cfg.c_values:
            run(f"linear_C{c}", {"kernel": "linear", "C": c}, "search")
        for c, gamma in product(cfg.c_values, cfg.gamma_values):
            run(f"raw_rbf_C{c}_g{gamma}", {"kernel": "rbf", "C": c, "gamma": gamma}, "search")
        for c, gamma, pca in product(cfg.c_values, cfg.gamma_values, cfg.pca_values):
            run(f"std_pca{pca}_C{c}_g{gamma}", {"kernel": "rbf", "C": c, "gamma": gamma,
                                              "standardize": True, "pca": pca}, "search")
    else:
        run("hog_linear", {**baseline, "feature": "hog"}, "feature_comparison")
        save_table(cfg.output / "feature_comparison.csv", rows[:2])
        # Strict ablation keeps the numeric gamma fixed; adaptive results are separately labelled.
        X = data.train[0].astype(np.float32).reshape(len(data.train[0]), -1) / 255
        g = float(1 / (X.shape[1] * X.var()))
        rbf = {"feature": "pixels", "kernel": "rbf", "C": 1, "gamma": g}
        for name, params in [("M1_pixels_rbf", rbf),
                             ("M2_pixels_std", {**rbf, "standardize": True}),
                             ("M3_pixels_pca95", {**rbf, "standardize": True, "pca": .95})]:
            run(name, params, "fixed_migration")
        save_table(cfg.output / "migration_validation.csv", [r for r in rows if r["group"] == "fixed_migration"])
        for feature, c in product(["pixels", "hog"], cfg.c_values):
            run(f"{feature}_linear_C{c}", {"feature": feature, "kernel": "linear", "C": c}, "search")
        for c, pca in product([1, 10], [.90, .95, .99]):
            run(f"pixels_std_pca{pca}_C{c}", {"feature": "pixels", "kernel": "rbf", "C": c,
                                            "gamma": "scale", "standardize": True, "pca": pca}, "search")
        for c, pca in product([.1, 1, 10], [.90, .95]):
            run(f"hog_std_pca{pca}_C{c}", {"feature": "hog", "kernel": "rbf", "C": c,
                                         "gamma": "scale", "standardize": True, "pca": pca}, "search")

    routine_indices = [i for i, r in enumerate(rows) if r["group"] in ("baseline", "search")]
    routine_index = max(routine_indices, key=lambda i: rows[i]["macro_f1"])
    routine = dict(candidates[routine_index])
    routine_name = rows[routine_index]["model"]
    routine_model = build_pipeline(routine, settings(cfg)).fit(*data.train)
    # Resolve scale exactly once on the reference, then freeze the SAME numeric value across strategies.
    if routine["kernel"] == "rbf":
        routine["gamma"] = float(routine_model.steps[-1][1]._gamma)
    run("strategy_reference", routine, "strategy")
    reference_pred = predictions["strategy_reference"]
    diagnostics(cfg, data, reference_pred, "routine_validation")
    if cfg.task == 2:
        for feature in ("center", "deskew", "deskew_half", "blocks", "profiles"):
            run(f"strategy_{feature}", {**routine, "digit_feature": feature}, "strategy")
            run(f"linear_{feature}", {**baseline, "digit_feature": feature}, "linear_strategy")
        run("strategy_shift", {**routine, "augment": True}, "strategy")
        for feature, c in product(["blocks", "profiles"], [1, 10, 100]):
            run(f"tuned_{feature}_C{c}", {"kernel": "rbf", "C": c, "gamma": "scale",
                                        "digit_feature": feature}, "strategy_search")
    else:
        # Select target pairs BEFORE any autonomous strategy is evaluated.
        pairs = choose_pairs(data.validation[1], reference_pred)
        save_json(cfg.output / "fixed_confusion_pairs.json", {"pairs": pairs, "source": "routine_validation",
                                                               "data_fingerprint": data.signature})
        p_rows = pair_rows(data.validation[1], reference_pred, pairs, data.names, "strategy_reference")
        for feature in ("hog_shape", "hog_multiscale", "hog_multiscale_shape"):
            run(f"strategy_{feature}", {**routine, "feature": feature}, "strategy")
            diagnostics(cfg, data, predictions[f"strategy_{feature}"], f"{feature}_validation")
            p_rows += pair_rows(data.validation[1], predictions[f"strategy_{feature}"], pairs,
                                data.names, f"strategy_{feature}")
        save_table(cfg.output / "confusion_pair_comparison.csv", p_rows)
        class_rows = []
        _, _, ref_f1, _ = precision_recall_fscore_support(data.validation[1], reference_pred,
                                                        labels=np.arange(10), zero_division=0)
        for name in [r["model"] for r in rows if r["group"] == "strategy"]:
            p, r, f, n = precision_recall_fscore_support(data.validation[1], predictions[name],
                                                        labels=np.arange(10), zero_division=0)
            class_rows += [{"model": name, "class": k, "label": data.names[k], "precision": p[k],
                            "recall": r[k], "f1": f[k], "support": int(n[k]),
                            "delta_f1_vs_reference": f[k] - ref_f1[k]} for k in range(10)]
        save_table(cfg.output / "strategy_class_changes.csv", class_rows)

    eligible = [i for i, r in enumerate(rows) if r["group"] in
                ("baseline", "search", "strategy", "strategy_search")]
    winner = max(eligible, key=lambda i: rows[i]["macro_f1"])
    save_table(cfg.output / "all_validation.csv", rows)
    save_table(cfg.output / "search_validation.csv", [r for r in rows if r["group"] == "search"])
    save_table(cfg.output / "strategy_comparison.csv", [r for r in rows if r["group"] in
                                                       ("strategy", "linear_strategy")])
    save_table(cfg.output / "strategy_tuning.csv", [r for r in rows if r["group"] == "strategy_search"])
    diagnostics(cfg, data, predictions[rows[winner]["model"]], "selected_validation")
    indices = np.load(cfg.output / "indices.npz", allow_pickle=False)["val"]
    np.savez_compressed(cfg.output / "validation_predictions.npz", dataset_index=indices,
                        y_true=data.validation[1], **predictions)
    freeze_selection(cfg, data, candidates, rows, winner, {"baseline": baseline, "routine": routine})
    chosen = read_json(cfg.output / "selected_config.json")
    chosen.update({"selected_name": rows[winner]["model"], "routine_name": routine_name,
                   "strategy_numeric_gamma": routine.get("gamma"),
                   "all_candidates_sha256": file_digest(cfg.output / "all_validation.csv"),
                   "test_used_in_selection": False,
                   "provenance": "New integrated run; pre-existing upstream test results were already public. "
                                 "No test metric is used in this selection function."})
    save_json(cfg.output / "selected_config.json", chosen)
    print(f"LOCKED Task {cfg.task}: {chosen['selected_name']}", flush=True)


def ratios_validate(base, data_dir=None):
    base = Path(base)
    root = base / "ratios"
    if (root / "test_results.csv").exists():
        raise ValueError("比例实验已测试；请使用新输出目录")
    records = []
    for task, fractions in [(2, [.375, .25, .125]), (3, [.4, .3, .2])]:
        for fraction in fractions:
            tag = f"{'digits' if task == 2 else 'fashion'}_val{fraction}"
            out = root / tag
            cfg = get_task_config(task, output=out, data_dir=data_dir)
            cfg = replace(cfg, indices_dir=out, digits_val_ratio_in_dev=fraction,
                          fashion_val_ratio=fraction)
            data = load_dataset(cfg)
            parameters = {"kernel": "linear", "C": 1}
            if task == 3:
                parameters["feature"] = "pixels"
            model, pred, row = validation_candidate(parameters, settings(cfg), data.train, data.validation, tag)
            row.update({"dataset": cfg.dataset, "n_train": len(data.train[1]),
                        "n_validation": len(data.validation[1]), "n_test": len(data.test[1]),
                        "train_accuracy": accuracy_score(data.train[1], model.predict(data.train[0]))})
            path = out / "trained_subset.joblib"
            joblib.dump(model, path)
            ids = np.load(out / "indices.npz", allow_pickle=False)
            np.savez_compressed(out / "validation_predictions.npz", dataset_index=ids["val"],
                                y_true=data.validation[1], predicted=pred)
            record_environment(cfg, "validate")
            records.append({"tag": tag, "task": task, "fraction": fraction,
                            "data_fingerprint": data.signature, "parameters": parameters,
                            "model_sha256": file_digest(path), "validation": row})
            print(f"Ratio {tag}: train={row['n_train']} val={row['n_validation']} acc={row['accuracy']:.4f}", flush=True)
    # Plan is frozen before main test stage; each ratio model retains its training subset.
    selected = {f"task{t}": file_digest(base / f"task{t}/selected_config.json") for t in (2, 3)}
    save_json(root / "plan.json", {"models": records, "main_selection_sha256": selected,
                                   "test_used_in_selection": False})
    save_table(root / "validation.csv", [r["validation"] for r in records])


def ratios_test(base, data_dir=None):
    base = Path(base)
    root = base / "ratios"
    plan = read_json(root / "plan.json")
    for task, sha in plan["main_selection_sha256"].items():
        if file_digest(base / task / "selected_config.json") != sha:
            raise ValueError("主实验锁定配置已改变，比例测试拒绝继续")
        if not (base / task / "test_manifest.json").exists():
            raise ValueError("先完成主实验锁定后的最终测试")
    rows = []
    for record in plan["models"]:
        out = root / record["tag"]
        cfg = replace(get_task_config(record["task"], output=out, data_dir=data_dir), indices_dir=out,
                      digits_val_ratio_in_dev=record["fraction"], fashion_val_ratio=record["fraction"])
        data = load_dataset(cfg)
        if data.signature != record["data_fingerprint"]:
            raise ValueError("比例实验数据发生变化")
        if file_digest(out / "trained_subset.joblib") != record["model_sha256"]:
            raise ValueError("比例实验模型发生变化")
        model = joblib.load(out / "trained_subset.joblib")
        pred = model.predict(data.test[0])
        row = metric_row(data.test[1], pred, record["tag"], record["validation"]["fit_seconds"],
                         record["parameters"], record["validation"]["dimensions"])
        row.update({k: record["validation"][k] for k in ("dataset", "n_train", "n_validation", "n_test")})
        ids = np.load(out / "indices.npz", allow_pickle=False)["test"]
        np.savez_compressed(out / "test_predictions.npz", dataset_index=ids, y_true=data.test[1], predicted=pred)
        rows.append(row)
    save_table(root / "test_results.csv", rows)
    save_json(root / "test_manifest.json", {"plan_sha256": file_digest(root / "plan.json"),
                                           "training_during_test": False})


def run_task(cfg, stage):
    if stage == "validate":
        return validate(cfg)
    data = load_dataset(cfg)
    if stage == "refit":
        refit_final_models(cfg, data)
    else:
        evaluate_test(cfg, data)
