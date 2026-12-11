# 项目二：SVM 图像分类完整实验

完成 Task 1、Task 2、Task 3、五人分工对应实验与数据划分比例对照。正式结果只使用 `results/final/`。

## 已完成内容

- Task 1：原始像素线性基线、分层固定划分、数据样例、验证混淆矩阵和5张错分图。
- Task 2：核函数/标准化/PCA单变量对照、48组常规搜索、数字自主策略、消融与最终测试。
- Task 3：像素/HOG固定参数对照、方法迁移、18组常规搜索、3个服装自主策略及类别收益分析。
- 比例实验：数字约5:3:2、6:2:2、7:1:2；服装开发集6000/4000、7000/3000、8000/2000。每个数据集固定同一批测试样本。
- 同一环境真实运行，包含最终模型、配置、逐样本预测、图表、报告和结果审计。

## 正式测试结果

| 数据 | 模型 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| digits | 原始像素+线性C=1 | 97.78% | 0.9775 |
| digits | 原始像素+RBF C=10 | 99.44% | 0.9944 |
| Fashion-MNIST | 像素+线性C=1 | 82.80% | 0.8263 |
| Fashion-MNIST | 常规HOG参照 | 89.00% | 0.8897 |
| Fashion-MNIST | 多尺度HOG+形状/强度融合 | 89.95% | 0.8994 |

服装自主策略在验证集上89.70%，参照89.15%；最终测试比常规参照高0.95个百分点。两组目标类别在验证阶段未同时改善：T-shirt/Shirt双向错分41→44，Pullover/Shirt为31→30。保留所有下降结果，不声称统计显著。

## 环境与数据

推荐 Python 3.10 或以上；本次实际环境见 `requirements-lock.txt` 和 `results/final/task3/environment_validate.json`。

```powershell
python -m pip install -r requirements.txt
# 如果本地已有课程提供的压缩包：
python prepare_data.py --archive ../fashion-mnist-master.zip
```

完整离线提交包已含 `datasets/fashion/` 的四个官方IDX.gz文件；源码包不含这些大文件。
Fashion官方来源：https://github.com/zalandoresearch/fashion-mnist 。digits由scikit-learn提供。

## 一条命令重现

```powershell
python run_project.py --stage all --output results/reproduced
python verify_project.py --output results/reproduced
```

已完成测试的目录不允许再次validate覆盖。为新运行指定新的输出目录；不要删除锁定记录后在同一结果目录调参。
可分阶段运行（`--output`保持一致）：

```powershell
python run_project.py --stage validate --output results/reproduced
python run_project.py --stage refit --output results/reproduced
python run_project.py --stage test --output results/reproduced
python run_project.py --stage report --output results/reproduced
```

所有验证、策略选择和比例计划先锁定，再重训和测试；report只读结果出图出报告。
`main.py --task 1/2/3 --stage validate/refit/test`也接入相同实现。Task 1只允许validate。

## 五人分工与入口

| 成员 | 内容 | 独立入口 |
|---|---|---|
| 李逸俊 | 数字基线与两个数据集比例对照 | `experiments/member1_baseline_split.py` |
| 孟令泉 | 数字常规对照与搜索 | `experiments/member2_digits_ablation.py` |
| 王子天 | 数字自主策略与最终评价 | `experiments/member3_digits_strategy.py` |
| 张艺 | 服装特征与方法迁移 | `experiments/member4_fashion_features.py` |
| 葛丰硕 | 服装自主策略、最终评价与整合 | `experiments/member5_fashion_strategy.py` |

成员2/3入口共享Task 2完整验证实现，成员4/5入口共享Task 3完整实现，避免不同入口的数据与选型规则分叉；同一Task不需要重复validate。
成员1的比例validate需要Task 2/3锁定配置；比例test需要主实验最终测试已完成。完整运行优先使用 `run_project.py`。

## 目录

```text
run_project.py                 完整分阶段入口
verify_project.py              9项回归测试与结果一致性审计
prepare_data.py                从课程压缩包准备官方服装数据
features.py                    数字特征、增强、服装多尺度/形状特征
model.py / data.py             公共Pipeline、固定数据和索引
train.py / test.py             配置锁定、重训、只预测测试
experiments/complete_workflow.py  统一实验定义与比例流程
results/final/task1/           数字基线
results/final/task2/           数字对照、策略、锁定配置、模型与测试
results/final/task3/           服装对照、策略、类别变化、模型与测试
results/final/ratios/          固定模型、样本量对照与预先锁定计划
results/final/figures/         PNG、PDF、SVG图表
results/final/verification.json  自动检查记录
docs/final_report.md           可编辑报告内容
output/pdf/project2_report.pdf 全组PDF报告
output/pdf/member5_report.pdf  葛丰硕部分的单独摘录
results/upstream/              原始成员结果档案
experiments/upstream/          原始成员代码档案，不是正式入口
docs/upstream/                 原始成员报告档案
```

## 实验边界

- 固定种子42，混淆矩阵真实类别为行、预测为列。全部预测包含原始样本索引。
- StandardScaler/PCA只在当前训练数据拟合；最终主实验在训练+验证数据重新拟合。
- 单变量策略对照固定实际数值gamma；允许重新选择gamma的搜索单独保存。
- 验证Macro-F1最大，并列取先列出的候选；不以耗时或测试成绩破平局。
- 两组服装易混类别在参照验证预测中选定，后续验证和测试不重新换组。
- 比例模型保留各自训练样本量，测试阶段不合并训练+验证，也不调用fit。
- 上游数字测试成绩已经公开；本次复现不宣称数字测试集从未被观察。新增选择仅使用验证结果。
- 同机计算线程限制2；计时含特征处理、预处理和训练，不含读取数据、下载、预测与绘图；不直接与历史机器耗时比较。

本次整合补齐和修订后统一运行；成员名称沿用分工映射，原成员材料保留在upstream目录，不与本次正式结果混用。

## 检查和模型复用

```powershell
python verify_project.py
```

检查锁定配置、模型摘要、预测标签与索引、固定gamma、固定目标类别以及比例测试身份。
`results/final/task*/models/*.joblib`为本项目自己训练的Pipeline，包含全部特征转换和预处理；只能加载可信模型。
源码包不含大模型，完整提交包包含。按同一环境重新运行也会生成模型。
GitHub修订分支不新增NPZ二进制文件；索引和预测NPZ保留在本地源码/完整包，运行代码可重建。GitHub中的CSV保留指标和逐样本身份记录。

## 2026-12-11 成员原始交付补收

李逸俊直接提供的57个原始文件已归档至 `submissions/member1_20261211/`，包含Task 1、两份比例对照及最终测试CSV、Word验证稿。
核对说明见 [补收与核对](docs/member1_received_20261211.md)，逐组差异见 [结果对照表](docs/member1_result_comparison.csv)。
数字三组与整合版一致；服装前两组实际训练/验证名单不同，不能混作同一划分。正式PDF及 `results/final/` 继续使用既有统一运行结果。
原包未含6个比例模型，Word尚未写入最终测试数据；保留原件，并由核对说明记录实际交付状态。
可使用 Node 执行 `node tools/audit_member1.mjs` 复核索引和结果表，不执行收到的代码、不重新训练。