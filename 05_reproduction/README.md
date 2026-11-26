# 05_reproduction — 最小复现脚本集

面向读者的最小复现脚本集：只读 `../02_data/` 的 CSV → 计算指标 → 打印，
不含任何通过/失败判定。

## 脚本

| 脚本 | 对应论文项 | 运行 |
|---|---|---|
| `reproduce_confusion_kappa.py` | Fig. ConfusionMatrix1（OAMF，κ=0.64）、Fig. ConfusionMatrix2（DCS，κ=0.34），N=2142 | 仓库根目录：`python 05_reproduction/reproduce_confusion_kappa.py` |
| `reproduce_generalization.py` | Tab. cross_location Type 1 行（94.7%/90.2%，n=132）、Type 2 行（87.2%/92.3%，n=78）及 Fig. growth_stage_results 中对应混淆矩阵；Type 3 行人工标注未随源提供，脚本如实留白 | 仓库根目录：`python 05_reproduction/reproduce_generalization.py` |

McNemar 精确检验见 `../04_statistics/calculate_mcnemar.py`。

## 目录内容

- `figures/annotator1/`、`figures/annotator2/`：标注工具自动生成的
  机器 vs 人工混淆矩阵、fresh vs correct 对比图（复现材料）。
- `figures/generated/`：运行 `reproduce_confusion_kappa.py` 生成的
  混淆矩阵图（随脚本运行更新）。

## 数值对应说明

源数据集内部命名 `type1/type2/type3` 与论文表中的 Type 编号不一致：
132 株数据集（源内名 `type3`）对应论文 Type 1 行；78 株数据集（源内名
`type1`）对应论文 Type 2 行。对应关系以数据实跑核对为准（详见脚本输出）。

论文 Type 3 行（不同地点，n=128）的机器与人工逐株层级记录
均不在数据源内，本仓库如实留白（见根 README）。
