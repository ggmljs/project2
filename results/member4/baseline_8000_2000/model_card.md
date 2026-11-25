# 8000/2000 原始像素 + 线性 SVM（C=1）基线运行记录

- 数据：本地官方 Fashion-MNIST IDX.gz；种子 42；训练 8000 / 验证 2000；
  测试子集 2000 张已固定但**未评价**（归葛丰硕）。
- 索引：`indices.npz`（键 `dev` / `train` / `val` / `test`）。
- 预处理：`uint8 / 255 -> float32`，展平成 784 维；**不标准化、不 PCA**。
- 模型：`SVC(kernel="linear", C=1)`，其余取 scikit-learn 默认。
- 特征维数：784。
- 验证 Accuracy：**0.8225**；验证 Macro-F1：**0.8230**；错分 355 / 2000。
- 特征 + 训练耗时：1.63 s（wall time，含像素展开与拟合，不含读文件与预测）。
- 设备与库：见 `environment_baseline.json`；完整配置见 `run_config_baseline.json`。
- 数据指纹：`4fd1055067acc9b5…`（重跑应一致）。
