# Task 2 数字常规改进与参数选择

> 数字自主策略、训练集加验证集重训以及最终测试由王子天完成。

## 1 数据与实验范围

实验使用 `sklearn.datasets.load_digits()`。数据共 1797 张 8×8 灰度图，展开成 64 维，
类别为 0 到 9。

数据划分直接采用李逸俊提供的 6:2:2 共享索引：

| 划分 | 样本数 |
|---|---:|
| 训练 | 1077 |
| 验证 | 360 |
| 测试 | 360 |

共享索引文件为 `datasets/digits_indices.npz`，SHA-256 为
`fcef64321db5b669e51322848f03f8f6e47c873949c17f62c9b0591749826da1`。
三组索引无交、无重、无漏。本轮只读取训练和验证数据，没有构造或评价测试集。

固定对照中 D1、D2、D3 使用相同的 C=1 和相同的数值 gamma。该 gamma 只由训练集计算：

```text
gamma = 1 / (64 × Var(X_train)) = 0.0004301190879393954
```

## 2 单变量对照结果

| 模型 | 改动 | 输出维数 | Accuracy | Macro-F1 | 特征处理+训练耗时 |
|---|---|---:|---:|---:|---:|
| D0 | 原始像素 + Linear | 64 | 0.9861 | 0.9861 | 0.021 s |
| D1 | 原始像素 + RBF | 64 | 0.9972 | 0.9972 | 0.012 s |
| D2 | StandardScaler + RBF | 64 | 0.9111 | 0.9114 | 0.025 s |
| D3 | StandardScaler + PCA(95%) + RBF | 38 | 0.9139 | 0.9139 | 0.033 s |

![D0-D3 精度与耗时对比](../results/member2/ablation_metrics_cost.png)

从 D0 到 D1 只改变了核函数，验证 Accuracy 提高 1.11 个百分点。相比线性核，RBF
能够表达非线性决策边界，在该数据集上的验证结果更好。

从 D1 到 D2 只增加了 StandardScaler，同时按分工要求保留原来的数值 gamma。Accuracy
下降 8.61 个百分点。这个结果说明固定核宽与标准化后的数据尺度不匹配，不能直接据此
判断“标准化本身必然有害”。后续独立搜索中，重新选择 gamma 的标准化 RBF 最高验证
Accuracy 为 0.9944。

从 D2 到 D3 增加 PCA(95%)，维数由 64 降到 38，Accuracy 只提高 0.28 个百分点。
在这次短时间运行中，特征处理加训练耗时没有下降，因此 PCA 的主要价值是压缩表示，
不能仅根据一次墙钟时间就认定它一定节省运行时间。

由于单次训练只有毫秒级，表中耗时容易受首次加载和系统调度影响。精度和维数用于比较
模型，耗时只作为本次设备上的参考，不把很小的时间差当作稳定规律。

## 3 验证集参数选择

参数搜索与固定对照分开保存，共 48 组：

- 线性核 C={0.1, 1, 10}；
- 原始像素 RBF 核 C={0.1, 1, 10}，gamma={scale, 0.01, 0.1}；
- 标准化 RBF 核 C={0.1, 1, 10}，gamma={scale, 0.01, 0.1}，
  PCA 保留 {None, 0.90, 0.95, 0.99} 方差。

选择规则是验证 Macro-F1 最大者；并列时按候选顺序取第一个。

所选常规模型为：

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
| 特征处理+训练耗时 | 0.011 s |

与 D0 相比，所选模型在 360 张验证图上把错分数从 5 张降到 1 张。由于只有一个固定
验证划分，这里只报告本次验证结果，不把它扩展为稳定结论。

全部 48 组结果见 `results/member2/search_validation.csv`。

## 4 错分和交接

所选模型唯一一张验证错例为原始数据索引 1632，真实类别 3，预测类别 9。错例图和
逐样本预测均保存在结果目录：

![所选常规模型验证错例](../results/member2/selected_errors.png)

交接给王子天的内容包括：

- `results/member2/handoff/selected_config.json`：完整配置、数据身份和验证指标；
- `results/member2/handoff/validation_reference_model.model`：只在训练集拟合的参考模型；
- `results/member2/handoff/validation_predictions.npz`：验证标签、索引及全部候选预测；
- `results/member2/selected_errors.png`、`selected_errors.json`：验证错例。

参考模型不是最终模型。王子天完成自主策略后，应合并 1077 张训练样本和 360 张验证样本
重新训练，再评价 360 张测试样本。本节没有根据测试结果修改候选。

给张艺的迁移说明见
`results/member2/handoff/transfer_to_member4.md`。

## 5 运行方法

在工程根目录执行：

```powershell
python -m pip install -r requirements.txt
python experiments/member2_digits_ablation.py
```

结果写入 `results/member2/`。重复运行会覆盖同名结果，精度和验证预测应保持一致，
耗时会出现正常波动。
