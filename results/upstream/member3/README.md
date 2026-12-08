# 成员三（王子天）Task 2 结果说明

## 数据与核对

- 数据：`sklearn.datasets.load_digits()`，1797 张 8×8 图像，共 10 类；
- 划分：复用李逸俊的共享索引 `datasets/digits_indices.npz`（1077 / 360 / 360），
  索引 SHA-256 与交接记录一致：`fcef64321db5b669e51322848f03f8f6e47c873949c17f62c9b0591749826da1`；
- 交叉核对：复现 D0（原始像素 + 线性 C=1）acc=0.986111、错分 5；复现参照模型（RBF C=10，gamma=scale）acc=0.997222、错分 1，与孟令泉交接记录一致。

## 自主策略

| 策略 | 说明 | 线性基线 acc / 错分 | 参照模型 acc / 错分 |
|---|---|---|---|
| S0_raw | 不改变特征，作为固定条件下的基线 | 0.9861 / 5 | 0.9972 / 1 |
| G1_com | 整数移位把强度重心移到图像中心 | 0.9667 / 12 | 0.9889 / 4 |
| G2_com_deskew | 二阶中心矩反剪切后再对齐重心 | 0.9722 / 10 | 0.9917 / 3 |
| G3_com_deskew05 | 半强度反剪切，避免过度校正 | 0.9556 / 16 | 0.9889 / 4 |
| F1_blocks | 补充局部强度分布，不改动原始像素 | 0.9889 / 4 | 0.9972 / 1 |
| F2_blocks_proj | 在 F1 基础上加入按总强度归一的投影特征 | 0.9889 / 4 | 0.9972 / 1 |
| A1_shift_aug5 | 训练集复制为上/下/左/右 ±1 平移共 5 个副本，验证/测试仍用原图 | 0.9000 / 36 | 0.9944 / 2 |

结论：
1. 8×8 digits 已是居中去斜版本（sklearn 数据集说明），重心对齐与去斜反而改变原有分布，
   验证集下降（线性基线 0.9861 → 0.9667）。
2. 局部结构特征（像素 + 2×2 块均值 + 行列投影）在**线性基线**上有正收益，
   在已调优的 RBF 参照模型上并列（该模型在 360 张验证集上只剩 1 张错分，处于饱和）。
3. 训练期平移增强在 8×8 已归一化数字上明显有害（边界被零填充破坏），如实记录为负结果。

## 锁定方案

- 规则：验证集 Macro-F1 最高 → 错分更少 → 维数更小 → 耗时更短；**先锁定，再评价测试集**。
- 锁定结果：S0 原始像素（对照），rbf C=10.0，维数 64，验证 acc=0.9972、Macro-F1=0.997260、错分 1。

## 文件

| 文件 | 内容 |
|---|---|
| `crosscheck_reproduce.csv` | D0 / 参照模型的复现与交接记录核对 |
| `error_diagnosis.json`、`errors_D0.png`、`errors_REF.png` | 验证集错分诊断 |
| `validation_fixed_conditions.csv`、`validation_compare.png` | 固定模型条件下切换策略的对照 |
| `strategy_samples.png` | 几何归一化的样例对比 |
| `selection_ranking.json`、`selected_config.json` | 锁定规则、候选排序与最终配置 |
| `handoff/` | 给葛丰硕的交接口：README、selected_config.json、model_card.json、test_results.csv、test_predictions.npz |
| `test_results.csv`、`test_confusion_*.png`、`test_errors_*.png`、`test_predictions.json` | 1437 张重训后的测试集结果 |
