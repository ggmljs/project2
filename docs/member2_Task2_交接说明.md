# 孟令泉 Task 2 交接说明

## 交接范围

本次完成数字手写识别 Task 2 的常规改进与验证集选参：

- D0-D3 单变量对照；
- C、gamma 和 PCA 的验证集搜索；
- 验证预测、混淆矩阵和错例；
- 给数字自主策略成员的参考模型和配置；
- 给服装实验成员的方法迁移说明。

本次没有实现数字自主策略，也没有合并训练集和验证集重训。数字最终测试仍由王子天完成。

## 接收人

### 王子天

接手数字自主策略和最终评价。应继续使用同一批 1077 张训练、360 张验证和 360 张测试
图片，不能重新划分。参考模型只在训练集上拟合，只能用于理解常规方案和验证结果。

### 张艺

接手数字方法向 Fashion-MNIST 的迁移。可参考 D0-D3 的四步结构、参数搜索范围和 gamma
估计规则，但服装数据必须重新在训练集上拟合预处理和选参。

## 交付文件

| 路径 | 内容 |
|---|---|
| `experiments/member2_digits_ablation.py` | 完整实验入口，包含 4 组固定对照和 48 组搜索 |
| `datasets/digits_indices.npz` | 李逸俊提供的数字 6:2:2 索引 |
| `results/member2/ablation_validation.csv` | D0-D3 的 Accuracy、Macro-F1、维数和耗时 |
| `results/member2/ablation_deltas.csv` | 相邻单变量改动造成的指标差 |
| `results/member2/search_validation.csv` | 48 组验证集参数搜索 |
| `results/member2/validation_predictions.csv` | 验证集真实标签、D0-D3 和所选模型预测 |
| `results/member2/selected_confusion_counts.csv` | 所选模型混淆矩阵计数 |
| `results/member2/selected_errors.json` | 错例的原始数据索引 |
| `results/member2/selected_errors.png` | 所选模型验证错例 |
| `results/member2/handoff/selected_config.json` | 数据身份、完整参数、搜索范围和验证指标 |
| `results/member2/handoff/validation_reference_model.model` | 只在训练集拟合的验证参考模型 |
| `results/member2/handoff/validation_predictions.npz` | 验证标签、索引及全部候选预测 |
| `results/member2/handoff/transfer_to_member4.md` | 给张艺的迁移说明 |
| `docs/孟令泉_Task2_交接说明.md` | 本文件 |
| `docs/孟令泉_Task2_实验报告.md` | 当前分工的实验报告，不是小组最终报告 |

## 王子天继续实验的步骤

1. 读取 `datasets/digits_indices.npz` 中的 `train`、`val` 和 `test`。
2. 使用与孟令泉相同的训练集、验证集和验证指标。
3. 从 `selected_errors.png`、`selected_confusion_counts.csv` 和预测文件查找错分原因。
4. 设计自主策略时固定其他条件，只改变策略开关。
5. 策略参数只能根据验证集确定。
6. 锁定最终方案后，合并 1077 张训练和 360 张验证样本，共 1437 张重新拟合。
7. 最后评价 360 张测试样本，且不能再根据测试成绩修改方案。

加载参考模型：

```python
import joblib

model = joblib.load(
    "results/member2/handoff/validation_reference_model.model"
)
```

读取交接预测：

```python
import numpy as np

with np.load(
    "results/member2/handoff/validation_predictions.npz",
    allow_pickle=False,
) as data:
    y_validation = data["y_validation"]
    validation_indices = data["validation_indices"]
    selected_name = "raw_rbf_C10_gamma_scale"
    selected_prediction = data[selected_name]
```

## 张艺迁移时注意

数字固定对照要求 D1-D3 使用相同的数值 gamma。跨特征空间迁移时不能直接照搬这个数，
应按照进入 SVC 的特征尺度重新计算：

```text
gamma = 1 / (特征维数 × 训练特征方差)
```

StandardScaler、PCA 和 HOG 都会改变输入尺度，因此必须使用当前特征空间重新估计的
gamma。固定对照与参数搜索仍要分表保存。

## 数据和测试边界

- 数据来源：`sklearn.datasets.load_digits()`。
- 总样本：1797 张。
- 划分：1077 / 360 / 360。
- 索引 SHA-256：`fcef64321db5b669e51322848f03f8f6e47c873949c17f62c9b0591749826da1`。
- 标准化和 PCA 只在当前训练集上拟合。
- 测试集没有用于训练、调参或评价。
- 本节结果只属于验证集，不外推到测试集或最终方案。

## 复现

在工程根目录执行：

```powershell
python -m pip install -r requirements.txt
python experiments/member2_digits_ablation.py
```

运行结束后检查 `results/member2/`。
