# 04_statistics — 统计分析

[English](#english) · [中文](#中文)

## English

- `calculate_mcnemar.py` aligns the Annotator 1 reference CSV and the DCS and OAMF prediction CSVs. It reports the paired 2 × 2 table, both accuracies, and the exact McNemar P value. The reported discordant counts are 118 and 436, with P = 7.75 × 10⁻⁴⁴.
- `paint_lielianbiao.py` (formerly `paint-lielianbiao.py`) plots the table using counts 1,244, 118, 436, and 344. It creates `mcnemar_table.png` and `mcnemar_table.pdf`.

Run these commands from `04_statistics/`. The test uses relative filenames and reads the CSVs from `02_data/`.

~~~bash
cd ../02_data && python ../04_statistics/calculate_mcnemar.py && cd ../04_statistics
python paint_lielianbiao.py
~~~

See [05_reproduction](../05_reproduction/) for the confusion matrices and Cohen’s κ.

## 中文

本目录收录论文的统计分析脚本（按项目原始内容收录）及由脚本生成的图表。

| 文件 | 说明 |
|---|---|
| `calculate_mcnemar.py` | McNemar 精确检验：对齐 `ground_truth_annotator1.csv`（真值）、`dcs_predictions.csv`（DCS）、`oamf_predictions.csv`（OAMF）三表，构建 2×2 列联表并输出 a/b/c/d、两模型准确率与 p 值。对应论文 Fig. McNemar（b=118, c=436, p=7.75×10⁻⁴⁴） |
| `paint_lielianbiao.py`（原 `paint-lielianbiao.py`，去空格重命名） | 按检验结果（a=1244, b=118, c=436, d=344）绘制 McNemar 列联表图，输出 `mcnemar_table.png` / `mcnemar_table.pdf`，对应论文 Fig. McNemar |
| `mcnemar_table.png` / `mcnemar_table.pdf` | 上述脚本生成的列联表图（论文图源） |

### 运行

```bash
# McNemar 检验（脚本使用相对文件名，需在 02_data 目录下运行）
cd ../02_data && python ../04_statistics/calculate_mcnemar.py && cd ../04_statistics

# 重绘列联表图
python paint_lielianbiao.py
```

脚本只读数据、计算并打印/绘图，不包含任何通过/失败判定。

### 相关目录

混淆矩阵与 Cohen's κ 的复现见 `../05_reproduction/reproduce_confusion_kappa.py`。
