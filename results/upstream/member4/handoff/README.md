# 交接包：Task 3 固定索引 + 8000/2000 像素线性基线

对象：李逸俊（比例对照）、葛丰硕（自主策略与最终测试）、组内其他成员。
来源：张艺（member4）Task 3，数据为工程内本地官方 Fashion-MNIST IDX.gz。

## 1 固定索引 `indices.npz`

| 键 | 数量 | 索引基准文件 | 用途 |
|---|---|---|---|
| `dev` | 10000 | `train-images-idx3-ubyte` | 开发样本 = `train ∪ val` |
| `train` | 8000 | `train-images-idx3-ubyte` | 训练 |
| `val` | 2000 | `train-images-idx3-ubyte` | 验证（选参、报告指标） |
| `test` | 2000 | `t10k-images-idx3-ubyte` | 测试子集（**本组未评价**） |

- dtype 均为 `int64`，取值范围 `0..59999`（dev/train/val）与 `0..9999`（test）。
- 抽取规则（种子 42）：
  - `dev`：官方训练集每类 `rng.choice(1000)`，再 `rng.shuffle`，`np.random.default_rng(42)`。
  - `test`：官方测试集每类 `rng.choice(200)`，同一 rng 继续抽样。
  - `train/val`：`train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=42)`。
- 已核验（可复跑）：`train ∩ val = ∅`；`sort(train ∪ val) == sort(dev)`；
  `train` 每类 800、`val` 每类 200、`test` 每类 200，完全分层。
- 注意：`dev` 与 `test` 来自不同文件，行号数值可能相同，**不能**用数值交集判断泄漏，
  判定泄漏要按「文件 + 行号」这个二元组。
- `indices_notes.json` 是同一份规则的机读版（比例对照时 6000/4000、7000/3000 的改法写在 `ratio_control_hint`）。

复现代码：

```python
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path("svm_project").resolve()))
from data import read_idx

d = Path("svm_project/datasets/fashion")
X  = read_idx(d / "train-images-idx3-ubyte.gz")   # (60000, 28, 28) uint8
y  = read_idx(d / "train-labels-idx1-ubyte.gz")
Xt = read_idx(d / "t10k-images-idx3-ubyte.gz")    # (10000, 28, 28)
yt = read_idx(d / "t10k-labels-idx1-ubyte.gz")

idx = np.load("svm_project/results/member4/indices.npz")
Xtr, ytr = X[idx["train"]],  y[idx["train"]]
Xva, yva = X[idx["val"]],    y[idx["val"]]
Xte, yte = Xt[idx["test"]],  yt[idx["test"]]
```

## 2 8000/2000 像素 + 线性 SVM 基线

唯一参数：`pixels`（784 维）+ `SVC(kernel="linear", C=1)`，`uint8/255 -> float32`，
**不标准化、不 PCA**。

| 项目 | 值 |
|---|---|
| 训练 / 验证 | 8000 / 2000 |
| 特征维数 | 784 |
| 验证 Accuracy | **0.8225** |
| 验证 Macro-F1 | **0.8230** |
| 错分 | 355 / 2000 |
| 特征 + 训练耗时 | 1.59 s（wall time，含像素展开与拟合，不含读文件与预测） |
| 设备 | Windows 10 (10.0.26200)，AMD64 Family 25 Model 97 |
| 库 | numpy 2.2.6 / pandas 2.3.3 / scikit-learn 1.7.2 / scikit-image 0.25.2 |
| 数据指纹 | `4fd1055067acc9b5…`（`run_record.json` 里有完整 sha256） |

## 3 文件清单

| 文件 | 说明 |
|---|---|
| `indices.npz` | 固定索引（键 `train` / `val` / `test` / `dev`） |
| `indices_notes.json` | 索引抽取规则、比例对照提示 |
| `run_record.json` | 基线完整运行记录：参数、划分、耗时、指标、指纹、种子 |
| `metrics.csv` | 单行指标表（便于并入总表） |
| `class_metrics.csv` | 10 类 precision / recall / F1 / support |
| `confusion_counts.csv` | 混淆矩阵计数，**真实类为行、预测类为列**，带行列名称 |
| `baseline_pixels_linear_C1/confusion_matrix.png` | 行归一化混淆矩阵图 |
| `baseline_pixels_linear_C1/errors.png` | 前 8 张错分样本（True / Pred 标注） |
| `baseline_pixels_linear_C1/errors.json` | 错分总数与前 8 张在验证集中的位置 |
| `baseline_pixels_linear_C1/classification_report.txt` | sklearn 分类报告原文 |
| `baseline_pixels_linear_C1/predictions.csv` | 逐样本真实标签与预测 |
| `model_card.md` | 人读版运行记录（本文件的第 2 节与之同源） |
| `environment_baseline.json` / `run_config_baseline.json` | 设备、库版本、种子与全部配置 |

## 4 边界说明

- 2000 张测试子集只被固定、**未被评价**：refit 与最终测试按分工归葛丰硕执行。
- 上述数字只反映验证集；把本基线写进报告时请注明「验证集」。
- 重跑命令（保证与本包一致）：

```powershell
$py = "D:\deepseekwork\svm_proj2\.venv\Scripts\python.exe"
& $py experiments/member4_baseline_pixels_linear.py --indices results/member4/indices.npz
```

重跑后 `run_record.json` 的 `data_fingerprint` 应与本包一致（耗时会有正常波动）。
