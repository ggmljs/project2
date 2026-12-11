# 孟令泉 Task 2 交接说明

接收人：

- 王子天：继续数字自主策略、训练集加验证集重训和最终测试。
- 张艺：把数字任务的常规改进方法迁移到服装数据。

## 1. 本次完成范围

本次只完成 Task 2 的常规改进和验证集选参，包括：

- D0-D3 单变量对照；
- C、gamma 和 PCA 的验证集搜索；
- 验证集逐样本预测、混淆矩阵和错例；
- 给后续成员的可加载参考模型和完整配置。

本次没有做数字自主策略，没有合并训练集与验证集重训，也没有评价 360 张测试图片。

## 2. 固定数据

数据来自 `sklearn.datasets.load_digits()`，共 1797 张 8×8 图片，展开后为 64 维。

直接复用李逸俊提供的索引：

```text
datasets/digits_indices.npz
```

| 划分 | 数量 | 用途 |
|---|---:|---|
| train | 1077 | 拟合标准化、PCA 和模型 |
| val | 360 | 对照、选参、预测和错例 |
| test | 360 | 保留，未评价 |

索引 SHA-256：

```text
fcef64321db5b669e51322848f03f8f6e47c873949c17f62c9b0591749826da1
```

## 3. 结果摘要

| 模型 | 做法 | 维数 | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| D0 | 原始像素 + Linear，C=1 | 64 | 0.9861 | 0.9861 |
| D1 | 原始像素 + RBF，C=1 | 64 | 0.9972 | 0.9972 |
| D2 | 增加 StandardScaler | 64 | 0.9111 | 0.9114 |
| D3 | 再增加 PCA(95%) | 38 | 0.9139 | 0.9139 |

D1、D2、D3 使用相同的数值 gamma：

```text
0.0004301190879393954
```

这个 gamma 只由训练数据计算。D2 下降说明标准化后的特征尺度与固定 gamma 不匹配，
不能直接解释为标准化无效。

独立验证搜索共 48 组，所选常规模型为：

| 参数 | 值 |
|---|---|
| 核函数 | RBF |
| C | 10 |
| gamma | scale |
| 标准化 | 否 |
| PCA | 无 |
| 输出维数 | 64 |
| 验证 Accuracy | 0.9972 |
| 验证 Macro-F1 | 0.9973 |

360 张验证图中错 1 张：原始数据索引 1632，真实类别 3，预测类别 9。

## 4. 文件说明

| 文件 | 内容 |
|---|---|
| `selected_config.json` | 数据身份、D0-D3 参数、搜索范围和所选模型完整参数 |
| `validation_reference_model.model` | 所选常规模型，只在 1077 张训练图上拟合 |
| `validation_predictions.npz` | 验证标签、索引、D0-D3 预测和全部搜索候选预测 |
| `../search_validation.csv` | 48 组搜索的完整指标和耗时 |
| `../validation_predictions.csv` | 可直接打开的验证集预测表 |
| `../selected_errors.png` | 所选模型验证错例 |
| `transfer_to_member4.md` | 给张艺的 gamma 和预处理迁移说明 |

参考模型不是最终模型。它用于核对本次验证结果，不能直接当作最终测试模型。

## 5. 王子天继续实验

先读取配置和验证预测：

```python
import json
import numpy as np

with open("results/member2/handoff/selected_config.json", encoding="utf-8") as f:
    config = json.load(f)

with np.load(
    "results/member2/handoff/validation_predictions.npz",
    allow_pickle=False,
) as predictions:
    y_validation = predictions["y_validation"]
    validation_indices = predictions["validation_indices"]
    d0_prediction = predictions["D0"]
    d1_prediction = predictions["D1"]
    d2_prediction = predictions["D2"]
    d3_prediction = predictions["D3"]
```

加载参考模型：

```python
import joblib

model = joblib.load(
    "results/member2/handoff/validation_reference_model.model"
)
```

后续要求：

1. 自主策略仍使用同一批 1077 张训练和 360 张验证图片。
2. 只改变策略开关，其他参数和数据处理保持不变。
3. 根据验证集错例和混淆矩阵设计策略。
4. 锁定方案后，合并 1077 张训练和 360 张验证图片，共 1437 张重新拟合。
5. 最后评价预留的 360 张测试图片。
6. 不能根据测试成绩回头修改候选。

## 6. 张艺继续实验

保留四步结构：

1. 原始特征 + Linear。
2. 原始特征 + RBF。
3. 增加 StandardScaler。
4. 再增加 PCA。

数字固定对照使用同一数值 gamma，搜索阶段允许 `gamma="scale"`。迁移到服装像素或
HOG 后，gamma 要按当前进入 SVC 的特征空间重新估计：

```text
gamma = 1 / (进入 SVC 的特征维数 × 训练特征方差)
```

标准化、PCA 或 HOG 会改变数据尺度，不能直接沿用原始数字像素的 gamma。

## 7. 复现命令

在工程根目录执行：

```powershell
python -m pip install -r requirements.txt
python experiments/member2_digits_ablation.py
```

运行后会重新生成 `results/member2/` 下的表格、图表、预测和交接文件。
