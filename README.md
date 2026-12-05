# project2 — SVM 图像分类（Task 3 服装基线、特征对照与方法迁移）

Fashion-MNIST 上的 SVM 实验：像素 vs HOG 特征对照、数字任务（标准化 / PCA / RBF）迁移到服装的
有效性验证、有界参数搜索与验证集选参。当前仓库收录 **张艺（成员 4）负责的 Task 3** 部分，
框架代码 `config.py` / `data.py` / `model.py` / `utils.py` / `visualize.py` / `tasks/` 一并保留，
以保证 `experiments/` 下的脚本可独立复跑。

## 目录

```text
.
├── config.py                 # 种子、数据规模、HOG 参数、类别名
├── data.py                   # IDX 读取、分层抽样与固定划分
├── model.py                  # 像素/HOG、标准化/PCA/SVC 的 Pipeline 组装
├── train.py / test.py        # 框架的训练、选参与测试阶段（Task 1/2/3 通用）
├── utils.py                  # 环境记录、CSV/JSON 保存、指纹、指标行
├── visualize.py              # 样例、混淆矩阵、错分图、分类报告
├── main.py                   # 统一入口（python main.py --task 3 --stage validate）
├── tasks/                    # 三个 Task 的方案定义
├── checks/test_workflow.py   # 流程边界检查
├── experiments/              # 本组（member4）的实验脚本
│   ├── member4_fashion_features.py       # 主入口：validate / report 两阶段
│   ├── member4_baseline_pixels_linear.py # 8000/2000 像素+线性 C=1 基线运行记录
│   └── member4_gamma_check_digits.py     # gamma 跨尺度问题的 digits 佐证
├── results/member4/          # 全部真实运行产物（表格、图、预测、索引）
│   ├── handoff/              # 交接口：给葛丰硕 / 李逸俊的固定索引与基线记录
│   └── validation/<模型>/    # 每个代表模型的分类报告、混淆矩阵、错分图、逐样本预测
└── docs/task3_member4_report.md  # Task 3 报告段落（8 节，可直接并入小组报告）
```

## 数据

使用 **本地官方 Fashion-MNIST** 的四个 IDX.gz 文件（`train-images-idx3-ubyte.gz`、
`train-labels-idx1-ubyte.gz`、`t10k-images-idx3-ubyte.gz`、`t10k-labels-idx1-ubyte.gz`，
官方划分 60000 / 10000，图像 28×28 uint8，10 类）。数据文件不进仓库，放到：

```text
datasets/fashion/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz
```

固定划分（种子 42，已导出索引 `results/member4/indices.npz`）：

| 键 | 数量 | 索引基准 | 用途 |
|---|---|---|---|
| `dev` | 10000 | 官方训练集 | 开发样本 = `train ∪ val`（每类 1000） |
| `train` | 8000 | 官方训练集 | 训练（每类 800） |
| `val` | 2000 | 官方训练集 | 验证 / 选参（每类 200） |
| `test` | 2000 | 官方测试集 | 测试子集（每类 200） |

`train ∩ val = ∅`、`sort(train ∪ val) == sort(dev)` 已核验。索引是相对 IDX 文件的行号，
`dev/train/val` 索引进 `train-images`，`test` 索引进 `t10k-images` —— 两个文件的行号数值会重复，
判断泄漏要按「文件 + 行号」的二元组，不能只看数值交集。

## 运行

```powershell
$py = "<你的 venv>\Scripts\python.exe"

# 主实验：27 组有界搜索 + 迁移链 + 全部图表与报告
& $py experiments/member4_fashion_features.py --stage validate
& $py experiments/member4_fashion_features.py --stage report

# 8000/2000 像素 + 线性 C=1 基线运行记录
& $py experiments/member4_baseline_pixels_linear.py --indices results/member4/indices.npz

# gamma 跨尺度问题的 digits 佐证（可选）
& $py experiments/member4_gamma_check_digits.py
```

依赖见 `requirements.txt`（numpy / pandas / scikit-learn / scikit-image / matplotlib / joblib）。
`--stage report` 只读已有 CSV 重新出图与出报告，不重新训练。

## 主要结论

**① 像素 vs HOG（同划分、同 linear、同 C=1）**

| 模型 | 维数 | 验证 Accuracy | 验证 Macro-F1 | 特征+训练耗时 |
|---|---|---|---|---|
| 像素 F0 | 784 | 0.8225 | 0.8230 | 1.68 s |
| HOG F1 | 1296 | 0.8515 | 0.8507 | 6.26 s |

HOG 高 **+2.90 个百分点**，代价是耗时 **3.7 倍**；两者只差特征，差距可归因于特征表达。
HOG 设置：9 方向 / 4×4 像素单元 / 2×2 单元块 / L2-Hys，28×28 输出 1296 维
（7×7=49 单元 → 6×6=36 块 → 36×36 分量 = 1296）。

**② 数字方法迁移到服装（M1→M4 每步只改一处）**

| 阶段 | 改动 | 维数 | 验证 Macro-F1 |
|---|---|---|---|
| M1 | 像素 + RBF | 784 | 0.8509 |
| M2 | + StandardScaler | 784 | 0.8548 |
| M3 | + PCA(95%) | 241 | 0.8579 |
| M4 | HOG 上套用同一组合 | 388 | **0.8909** |

RBF 是主要收益来源；标准化与 PCA 主要是降维与加速，迁移到服装后仍有正收益但边际递减。

**③ gamma 必须跟着特征尺度一起迁移**

把原始像素空间的数值 gamma 直接搬到标准化 / PCA 之后会崩掉，且崩的不是算法而是尺度：

| 反例 | 沿用的 gamma | 验证 Accuracy |
|---|---|---|
| X1 标准化 + RBF | 0.0101429（原始像素尺度） | 0.7170 |
| X2 标准化 + PCA95 + RBF | 0.0101429 | 0.7655 |
| X3 HOG + std + PCA95 + RBF | 0.0400396（原始 HOG 尺度） | 0.1475 |
| X4 HOG 全链沿用像素 gamma（字面执行"同数值 gamma"） | 0.0101429 | 0.4000 |

正解是 `1/(维数 × 进入 SVC 的特征方差)` 在每一级特征空间重新取值。同一现象在 digits 上复现
（`experiments/member4_gamma_check_digits.py`：0.9911 → 沿用 0.9067 → 重算 0.9800）。

**④ 选参与错分来源**

27 组有界搜索（线性核 C∈{0.1,1,10}；标准化+PCA∈{0.9,0.95,0.99}+RBF 的 C×gamma 组合；
HOG 上同组合），选定 `hog_std_pca0.95_rbf_C1`：验证 Accuracy 0.8915、Macro-F1 0.8909、388 维。
逐类 F1 最低是 **Shirt 0.702**；混淆几乎全在上装内部（T-shirt↔Shirt 双向 41 次、
Pullover↔Shirt 31 次），属数据固有歧义。

## 成员三（王子天）Task 2：数字自主策略与最终评价

数字手写识别（`load_digits`，1077 / 360 / 360 共享索引）上的自主改进策略与最终测试，入口：

```powershell
& $py experiments/member3_digits_strategy.py --stage validate   # 错分诊断 + 策略对照 + 验证集选参 + 锁定（不碰测试集）
& $py experiments/member3_digits_strategy.py --stage finalize   # 1437 张重训 + 360 张测试集评价
```

结论（详见 `docs/member3_Task2_实验报告.md`、结果在 `results/member3/`）：

| 项目 | 结果 |
|---|---|
| 几何归一化（重心对齐 / 去斜） | 负收益：线性基线 0.9861 → 0.9667/0.9722，参照模型 0.9972 → 0.9889/0.9917 |
| 局部结构特征（像素 + 块均值 + 行列投影） | 线性基线 0.9861 → **0.9889**（错分 5→4）；参照模型持平 0.9972 |
| 训练期平移增强（±1，5 副本） | 明显有害：线性 0.9000，参照 0.9944 |
| 锁定方案（验证集规则） | 原始像素 + RBF C=10（= 孟令泉参照配置），验证 0.9972 / 1 个错分 |
| 最终测试（1437 重训 → 360 测试） | 基线 0.9778（8 错）→ 最终 **0.9944**（2 错） |

注意：本节在 Python 3.7 + scikit-learn 0.19.2 上运行，`gamma="scale"` 已按定义换算成数值 gamma，
准确率与组内 3.12 环境一致，但**耗时不可跨机比较**。

## 边界

- **2000 张测试子集未被评价**：refit 与最终测试按分工归葛丰硕执行。
- 上表所有数字均为**验证集**结果，不是测试集成绩。
- 标准化 / PCA 只在当前训练数据上拟合，验证集与测试集从不参与拟合。

## 交接

| 对象 | 文件 |
|---|---|
| 葛丰硕（自主策略与最终测试） | `results/member4/member4_reference_config.json`、`results/member4/validation/*/errors.png`、`confusion_pair_*.png` |
| 李逸俊（比例对照） | `results/member4/handoff/`（`indices.npz` + 基线完整运行记录 + `README.md`） |
| 小组报告 | `docs/task3_member4_report.md` |
