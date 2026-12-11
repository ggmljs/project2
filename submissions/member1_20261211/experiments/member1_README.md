# 李逸俊：digits 基线与划分比例对照

## 当前阶段

本入口完成 Task 1 的 digits 线性基线，以及 5:3:2、6:2:2、7:1:2 三组
训练/验证比例对照。三组固定使用同一批 20% 测试样本；验证阶段不预测测试集。

固定条件：

- 数据：`sklearn.datasets.load_digits()`
- 随机种子：42
- 特征：8×8 原始像素展开为 64 维
- 模型：`SVC(kernel="linear", C=1)`
- 不使用标准化或 PCA

## 运行

在项目目录执行：

```powershell
python experiments/member1_baseline_split.py
```

自定义结果与共享索引位置：

```powershell
python experiments/member1_baseline_split.py `
  --output results/member1/digits_split_comparison `
  --shared-indices datasets/digits_indices.npz
```

运行检查：

```powershell
python -m unittest discover -s checks -v
```

## 主要产物

- `digits_split_comparison_validation.csv`：三组验证指标、耗时和训练—验证差距。
- `digits_split_class_counts.csv`：每组、每个子集的逐类别实际数量。
- `indices/*.npz`：三组训练、验证和测试索引。
- `shared_digits_6_2_2_indices.npz`：交给 Task 2 成员复用的主实验索引。
- `models/*.joblib`：按各自训练子集拟合并保留的三组模型。
- `sample_size_vs_accuracy.png`、`sample_size_vs_fit_time.png`：两张比例对照图。
- `task1_baseline_6_2_2/`：Task 1 样例、验证混淆矩阵、预测明细和 5 张错例。
- `experiment_conditions.json`、`environment.json`：实验条件和运行环境。

CSV 中的测试指标在当前阶段保持空值，并标记为 `pending_group_plan_lock`。
全组方案锁定后，只允许对这三组预先保存的模型补充固定测试集指标，不得据测试结果
改变划分、模型或参数。

## Fashion-MNIST 比例对照

等待张艺共享索引期间，可运行临时固定索引版本验证全部流程：

```powershell
python experiments/member1_fashion_split.py
```

临时结果默认写入 `results/member1/fashion_split_comparison_provisional/`，并在表格中
标记为 `provisional_seed42_indices_replace_before_final_submission`，不能直接用于最终报告。

收到张艺的 `indices.npz` 后，使用新的正式结果目录重新运行：

```powershell
python experiments/member1_fashion_split.py `
  --fashion-indices "张艺提供的/indices.npz" `
  --output results/member1/fashion_split_comparison_official
```

共享文件可以包含 `train/val/test` 三个键，也可以包含 `dev/test` 两个键。程序会保留
张艺的 8000/2000 主实验划分，并从同一批 10000 张开发样本生成 6000/4000 和
7000/3000 对照。三组都只进行验证，不查看固定测试集成绩。

## 固定测试集评价

全组方案锁定后，从项目根目录运行：

```powershell
python experiments/member1_final_test.py
```

如果 Fashion-MNIST 的 IDX.gz 文件放在其他位置，可传入
`--fashion-data-dir "数据目录"`。脚本核对验证阶段的数据指纹与划分，
加载各比例提前保存的模型，输出 Accuracy、Macro-F1 和正确样本数。
digits 三组共用固定的 360 张测试图，Fashion-MNIST 三组共用固定的
2,000 张测试图。运行时只做预测。

两份 `*_split_comparison_final.csv` 分别位于
`results/member1/digits_split_comparison/` 和
`results/member1/fashion_split_comparison_official/`。原验证表可用于复核。
