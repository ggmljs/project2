# 孟令泉 Task 2 交接说明

接收人：王子天（自主策略与最终测试）、张艺（数字方法迁移）。

## 文件

- `selected_config.json`：固定对照参数、搜索范围、所选常规模型和验证指标。
- `validation_reference_model.model`：所选常规模型。只在 1077 张训练样本上拟合，用于复现验证结果，不是最终训练加验证重训模型。
- `validation_predictions.npz`：验证标签、原始数据索引、D0-D3 预测及全部搜索候选预测。
- `transfer_to_member4.md`：给张艺的标准化、PCA 和 gamma 迁移说明。

## 王子天使用方式

先用 `datasets/digits_indices.npz` 的 `train` 和 `val` 对齐样本。验证预测可直接从 NPZ 读取；模型也可用 joblib 加载。自主策略必须继续使用同一验证集比较。锁定方案后，再由王子天合并 train+val 重训并评价 test。本节没有使用测试集。

## 张艺使用方式

迁移时保留 D0-D3 的逐步对照结构。数字固定对照使用同一个数值 gamma；迁移到像素、标准化输出、PCA 输出或 HOG 后，gamma 必须按当前进入 SVC 的特征尺度重新估计。
