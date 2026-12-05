# 王子天 Task 2 交接说明

接收人：葛丰硕（整合全组报告与最终提交包），以及需要复用本节数据的组员。

## 1 本次完成范围

- Task 2 的**数字自主策略**：三族六个策略开关（几何归一化 / 局部结构特征 / 训练期平移增强），
  固定模型条件下只切换策略开关的验证集对照；
- 策略参数（特征组合 × C）的**验证集选参**，与固定对照分表；
- 按预先约定的规则**锁定方案**（评价测试集之前写入配置）；
- 合并 1077 训练 + 360 验证共 **1437 张**重训，评价固定的 **360 张**测试集；
- 本节报告文字与全部运行产物。

本节没有做：标准化 / PCA / 核函数与参数搜索（孟令泉），服装数据（张艺 / 葛丰硕），
数字以外的任何任务。

## 2 一句话结论

在已居中、去斜的 8×8 数字上，几何归一化与平移增强都是**负收益**；局部结构特征能把线性基线
从 98.61% 提到 98.89%，但在已调优的 RBF 参照模型上无效（验证集只剩 1 个错分，进入噪声区间）。
因此按规则锁定的最终方案与孟令泉的参照配置一致，测试集上相对基线提升 1.67 个百分点（8 → 2 个错分）。

## 3 可以直接使用的内容

| 用途 | 文件 |
|---|---|
| 报告文字（可直接并入小组报告对应小节） | `docs/member3_Task2_实验报告.md` |
| 策略对照表 | `results/member3/validation_fixed_conditions.csv`（表格见报告第 4 节） |
| 策略选参表 | `results/member3/strategy_tuning.csv`（报告第 5 节） |
| 验证集对比图 | `results/member3/validation_compare.png` |
| 错分证据图 | `results/member3/errors_D0.png`、`errors_REF.png` |
| 几何归一化样例对比 | `results/member3/strategy_samples.png` |
| 最终测试结果 | `results/member3/test_results.csv`（报告第 7 节） |
| 测试集混淆矩阵 / 错分图 | `results/member3/test_confusion_*.png`、`test_errors_*.png` |
| 锁定配置与规则 | `results/member3/selected_config.json`、`selection_ranking.json` |
| 交接口（一页看全） | `results/member3/handoff/README.md` + 其中的配置、模型卡、测试结果与逐样本预测 |

## 4 整合时注意

1. **不要改动锁定结论**。`selected_config.json` 里记录了 `test_used_in_selection: false`，
   锁定发生在测试集评价之前；整合时应保留这一顺序，否则"自主策略"一节的方法论会被质疑。
2. **测试集只评价过一次**。若后续有人重新跑 `--stage finalize`，只会重算同样的两个模型
   （基线 / 最终），不会产生新候选；不要拿测试结果换方案。
3. **环境差异要注明**。本节在 Python 3.7 + scikit-learn 0.19.2 上运行；`gamma="scale"` 已按定义
   换算为数值 gamma（`1/(维数×训练特征方差)`），因此与组内 3.12 环境的准确率、错分完全一致，
   但**耗时不可跨机器比较**。整组报告若把耗时并列展示，请只比较同一设备/环境的数据。
4. **负结果要保留**。几何归一化与平移增强的下降是真实结论（报告中给出原因），
   删掉会弱化"先诊断、再设计"的方法论。
5. 报告第 2 节引用了孟令泉的验证错分（索引 1632，真 3 → 预测 9），如果整合后该节顺序调整，
   注意别把它写成"孟令泉的结论"，那是本节复现后用于诊断的证据。

## 5 复现方式

```powershell
$py = "D:\anaconda\python.exe"     # 或组内统一的 3.12 虚拟环境

& $py experiments/member3_digits_strategy.py --stage validate   # 不碰测试集
& $py experiments/member3_digits_strategy.py --stage finalize   # 1437 重训 + 360 测试
```

两个阶段共用 `datasets/digits_indices.npz`（SHA-256 `fcef6432…26da1`，与交接记录一致），
脚本在启动时会校验索引互不交叠，并在 `results/member3/data_identity.json` 记录校验结果。
