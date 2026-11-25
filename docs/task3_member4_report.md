## Task 3 服装基线、特征对照与方法迁移（张艺）

### 1 数据来源与固定划分

- 数据来自 fashion-mnist-master.zip 内 `data/fashion/` 的四个官方 IDX.gz 文件，官方划分 60000/10000，图像 28×28 uint8，10 类。
- 类别：T-shirt/top、Trouser、Pullover、Dress、Coat、Sandal、Shirt、Sneaker、Bag、Ankle boot。
- 种子 42，从官方训练集分层抽取 10000 张开发样本（每类 1000），按 8:2 得 8000 训练 / 2000 验证；从官方测试集分层抽取 2000 张（每类 200）作为固定测试子集。
- 索引保存在 `results/member4/indices.npz`（键 `train` / `val` / `test` / `dev`），供葛丰硕与李逸俊复用；测试集身份全程不变。同一份数据的内部命名为 `member4_fashion_indices.npz`，两者内容一致。
- 数值缩放固定为 `uint8 / 255 -> float32`，写在 Pipeline 第一步，训练与验证保持一致。

### 2 像素与 HOG 固定条件对照

| 模型 | 特征维数 | 验证 Accuracy | 验证 Macro-F1 | 特征+训练耗时(s) |
|---|---|---|---|---|
| F0_pixels_linear | 784 | 0.8225 | 0.8230 | 1.77 |
| F1_hog_linear | 1296 | 0.8515 | 0.8507 | 6.22 |

- HOG 设置：9 方向、4×4 像素单元、2×2 单元块、L2-Hys 归一化，28×28 图像输出 1296 维。
  - 维数推导：28/4 = 7×7 = 49 个单元；2×2 单元块滑动得 6×6 = 36 个块；每块 2×2×9 = 36 个分量，36×36 = 1296 维。
- 在同一划分、同一核函数与 C=1 下，HOG 的验证准确率比像素高 +2.90 个百分点，但特征+训练耗时约为像素的 3.5 倍。两者只在特征上不同，因此差距可归因于特征表达本身。

### 3 数字方法迁移到服装

- 迁移链按孟令泉数字实验的 D0→D3 结构平移，每一步只增加一项改动。
- gamma 规则统一为 `1/(维数 × 进入 SVC 的特征方差)`，但**每一级都按当前特征空间重新取值**：像素未标准化时用原始像素尺度，标准化后按方差≈1 的量级，HOG 在其自身特征空间上重算。规则相同、数值不同，这样才能让“只改一处”的对照成立。
- 三个 gamma 数值全部只用 8000 张训练样本估计，验证集只用于比较与选参。
- 与分工文件的一处张力需要说明：Task 2 的要求是「D1、D2、D3 使用相同 C 和相同数值 gamma」。如果在服装上按字面执行（M1→M4 全程钉死 `0.0101429`），标准化一加就掉到 0.7170、HOG 上掉到 0.4000（X4，见下方反例），此时对照测到的是「gamma 尺度错了」，而不是「标准化 / PCA 有没有用」。因此本节的正式迁移链按「规则不变、数值随特征空间重算」执行，把字面执行的结果作为反例单独列出——两种读法都留了记录，读者可以自行取舍。

| 阶段 | 改动 | 维数 | gamma | 验证 Accuracy | 验证 Macro-F1 | 耗时(s) |
|---|---|---|---|---|---|---|
| M1_pixels_rbf | 像素 → RBF 核 | 784 | 0.0101429 | 0.8520 | 0.8509 | 1.70 |
| M2_pixels_std_rbf | 增加 StandardScaler | 784 | 0.00127551 | 0.8555 | 0.8548 | 2.16 |
| M3_pixels_std_pca95_rbf | 增加 PCA(95% 方差) | 241 | 0.00134264 | 0.8585 | 0.8579 | 1.29 |
| M4_hog_std_pca95_rbf | HOG 上套用同一组合 | 388 | 0.000812018 | 0.8915 | 0.8909 | 5.72 |

**尺度错配反例**（只改 gamma，其余与上表对应行完全相同）：

| 模型 | 沿用的 gamma | 维数 | 验证 Accuracy | 验证 Macro-F1 |
|---|---|---|---|---|
| X1_pixels_std_rbf_gamma_carried | 0.0101429 | 784 | 0.7170 | 0.7337 |
| X2_pixels_std_pca95_rbf_gamma_carried | 0.0101429 | 241 | 0.7655 | 0.7740 |
| X3_hog_std_pca95_rbf_gamma_carried | 0.0400396 | 388 | 0.1475 | 0.1051 |
| X4_hog_std_pca95_rbf_pixel_gamma_all_the_way | 0.0101429 | 388 | 0.4000 | 0.4469 |

- 把原始像素空间的 gamma 直接搬到标准化 / PCA 之后，标准化那一级的验证准确率从 0.8555 掉到 0.7170；HOG 上更极端，从 0.8915 掉到 0.1475。这说明“参数名字相同”不等于“参数可用”：迁移超参数时必须跟着特征尺度一起迁移。
- 该反例不是待选方案，不进入选参池，只用于解释迁移链条中 gamma 的处理。
- 同一现象在 digits 上也能复现（佐证脚本 `experiments/member4_gamma_check_digits.py`，64 维、种子 42、25% 验证）：原始像素 + RBF 用 `g_raw=0.110541` 得 0.9911；加标准化后仍沿用 `g_raw` 掉到 0.9067，按新尺度重算 `g_std=1/64=0.015625` 回到 0.9800。所以这不是服装特有的问题，而是“数值 gamma 跨尺度直接照搬”的普遍后果；该核对只作解释用，digits 的正式对照与选参仍由孟令泉负责。

### 4 逐类表现与错分来源

| 类别 | F0_pixels_linear | F1_hog_linear | M4_hog_std_pca95_rbf |
|---|---|---|---|
| T-shirt/top | 0.734 | 0.801 | 0.841 |
| Trouser | 0.960 | 0.982 | 0.969 |
| Pullover | 0.716 | 0.790 | 0.857 |
| Dress | 0.833 | 0.851 | 0.871 |
| Coat | 0.724 | 0.749 | 0.832 |
| Sandal | 0.901 | 0.923 | 0.954 |
| Shirt | 0.592 | 0.606 | 0.702 |
| Sneaker | 0.892 | 0.900 | 0.946 |
| Bag | 0.946 | 0.975 | 0.980 |
| Ankle boot | 0.932 | 0.929 | 0.957 |

- 逐类 F1 最低的是 **Shirt**（M4_hog_std_pca95_rbf 上 0.702），与混淆矩阵中上装类别的互相误判一致；Sandal / Bag / Trouser 等轮廓清晰的类别在各模型上都在 0.92 以上。

| 混淆对（所选方案，验证集 2000 张） | 双向合计 | 真实 A→B | 真实 B→A |
|---|---|---|---|
| T-shirt/top ↔ Shirt | 41 | 0.085 | 0.120 |
| Pullover ↔ Shirt | 31 | 0.080 | 0.075 |

- 混淆几乎全部集中在上装内部（T-shirt / Shirt / Pullover / Coat）：这些类别的像素轮廓与梯度分布高度重合，属于数据层面的固有歧义，继续在像素/HOG 上调整超参数的收益有限。
- 错分图与两类混淆图保存在 `validation/` 下（每模型一份），这是交给葛丰硕设计自主策略的直接依据；本节不评价测试集。

### 5 验证集选参（与固定对照分表）

- 有界搜索共 27 组：线性核 C∈[0.1, 1, 10]（像素、HOG 各 3 组）；标准化+PCA(∈[0.9, 0.95, 0.99])+RBF 的 C 与 gamma(数值规则 / "scale") 组合 18 组；HOG 上同一组合 3 组。没有做无边界网格搜索。
- 选择规则：验证 Macro-F1 最大者，平分取先列出者。选定 **hog_std_pca0.95_rbf_C1_gnumeric**，验证 Accuracy 0.8915、Macro-F1 0.8909、388 维、耗时 5.82s。

| 排名 | 候选 | 维数 | 验证 Macro-F1 | 耗时(s) |
|---|---|---|---|---|
| 1 | hog_std_pca0.95_rbf_C1_gnumeric | 388 | 0.8909 | 5.82 |
| 2 | hog_std_pca0.95_rbf_C10_gnumeric | 388 | 0.8899 | 6.09 |
| 3 | hog_linear_C0.1 | 1296 | 0.8768 | 5.51 |
| 4 | pixels_std_pca0.9_rbf_C10_gnumeric | 130 | 0.8721 | 1.19 |
| 5 | pixels_std_pca0.95_rbf_C10_gnumeric | 241 | 0.8672 | 1.33 |

- 线性核的最优 C 随特征而变（像素偏小 C 更好、HOG 也偏小 C），说明固定对照用 C=1 并不是两者各自的最优点，第 2 节的 784/1296 对照应理解为“同一条固定条件下的对照”，而不是“两个特征的最优表现”。
- 全部候选记录见 `search_validation.csv`；固定条件对照表不参与选参，避免把调参收益错误归因于某一项改动。

### 6 结论与交接

- 特征层面：在完全相同的划分与 linear/C=1 下，HOG（1296 维）比像素（784 维）高 +2.90 个百分点，代价是特征+训练耗时 3.5 倍。差距只来自特征表达，可直接归因。
- 方法迁移层面：数字任务的标准化 + PCA + RBF 组合迁移到服装后，验证 Macro-F1 由 M1 的 0.8509 变为 M2 0.8548、M3 0.8579、M4 0.8909；RBF 本身带来提升，标准化与 PCA 主要提供降维与加速，是否保留应按验证结果与耗时一并判断，不能默认沿用。
- gamma 必须在每一级特征空间重新取值，否则会出现与算法本身无关的掉点（见第 3 节反例），这是把数字实验迁移到服装时最容易出错的一处。
- 未评价 2000 张测试子集：refit 与最终测试由葛丰硕在锁定方案后执行；`member4_reference_config.json` 提供像素基线、HOG 参照与所选常规候选。
- 供李逸俊直接复用：`member4_baseline_8000_2000.json`（像素+线性 C=1 的 8000/2000 记录）、`baseline_8000_2000/`（该基线的完整运行记录：run_record.json、metrics.csv、逐类指标、混淆矩阵、预测、环境）与 `indices.npz`。

### 7 运行命令

```powershell
$py = "D:\deepseekwork\svm_proj2\.venv\Scripts\python.exe"
& $py experiments/member4_fashion_features.py --stage validate
& $py experiments/member4_fashion_features.py --stage report
& $py experiments/member4_gamma_check_digits.py   # 第 3 节 digits 佐证，可选
& $py experiments/member4_baseline_pixels_linear.py  # 8000/2000 像素线性基线运行记录
```

复用固定索引（葛丰硕 / 李逸俊）：

```python
from pathlib import Path
import numpy as np
from data import read_idx          # 本工程自带的 IDX 读取
from config import FASHION_NAMES

d = Path("datasets/fashion")
X  = read_idx(d / "train-images-idx3-ubyte.gz")   # (60000, 28, 28) uint8
y  = read_idx(d / "train-labels-idx1-ubyte.gz")
Xt = read_idx(d / "t10k-images-idx3-ubyte.gz")     # (10000, 28, 28)
yt = read_idx(d / "t10k-labels-idx1-ubyte.gz")

idx = np.load("results/member4/indices.npz")   # 键：train / val / test / dev
Xtr, ytr = X[idx["train"]],  y[idx["train"]]    # 8000
Xva, yva = X[idx["val"]],    y[idx["val"]]      # 2000，验证集
Xte, yte = Xt[idx["test"]],  yt[idx["test"]]    # 2000，测试子集
Xdev     = X[idx["dev"]]                          # 10000，train ∪ val
```

- 与 `config.get_task_config(3)` 的默认值一致（`fashion_dev_size=10000`、`fashion_val_ratio=0.20`、`fashion_test_size=2000`、`seed=42`），两种读数方式得到同一批索引。

环境：{'numpy': '2.2.6', 'pandas': '2.3.3', 'scikit-learn': '1.7.2', 'scikit-image': '0.25.2', 'matplotlib': '3.10.8', 'joblib': '1.5.3'}；计时为墙钟时间，含特征处理、标准化/PCA 与 SVM 拟合，不含读文件与预测。

### 8 交付清单

| 文件 | 用途 |
|---|---|
| `data_source.json / data_counts.csv` | 数据来源、官方划分、10 类名称与各划分每类样本数 |
| `samples.png` | 随机样例（像素视图），核对数据读取正确 |
| `indices.npz（= member4_fashion_indices.npz）` | 固定索引：train 8000 / val 2000 / test 2000 / dev 10000，供葛丰硕与李逸俊复用 |
| `indices_notes.json（= member4_fashion_indices.json）` | 索引抽取规则与比例对照提示 |
| `feature_comparison.csv / feature_cost.png` | 像素 vs HOG 固定条件对照（精度与耗时） |
| `hog_settings.csv / hog_preview.png` | HOG 参数记录与像素/HOG 可视化对照 |
| `migration_validation.csv / migration.png` | M1→M4 迁移链（每级只改一处） |
| `gamma_scale_check.csv / gamma_scale_check.png` | 尺度错配反例（含字面执行 X4） |
| `search_validation.csv / search_dims_accuracy.png` | 27 组有界搜索与维数-精度关系 |
| `selected_config.json` | 验证集选定方案、完整参数、数据指纹 |
| `validation_class_metrics.csv` | 逐类 precision / recall / F1 |
| `validation_predictions.npz` | 验证集逐样本预测（四个代表模型 + 真实标签） |
| `validation/<模型>/` | classification_report.txt、confusion_counts.csv、confusion_matrix.png、errors.png/json、predictions.csv |
| `validation/confusion_pair_*.png、confusion_pairs.csv` | 上装内部两类混淆的双向比率 |
| `member4_reference_config.json` | 交葛丰硕：像素基线 + HOG 参照 + 所选常规候选 |
| `member4_baseline_8000_2000.json` | 交李逸俊：8000/2000 像素+线性 C=1 基线记录 |
| `baseline_8000_2000/` | 同一基线的完整运行记录：run_record.json、metrics.csv、class_metrics.csv、confusion_counts.csv、confusion_matrix.png、errors.png、predictions.csv、model_card.md、environment_baseline.json |
| `handoff/` | 打包给李逸俊/葛丰硕的交接目录：indices.npz、indices_notes.json、基线运行记录与 README.md（含复现代码与边界说明） |
| `environment_validate.json / run_config_validate.json` | 运行设备、库版本、种子与全部配置 |
