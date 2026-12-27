# 03_annotation — 人工标注工具

[English](#english) · [中文](#中文)

## English

These graphical tools annotate per-plant root-region images. Contact the corresponding authors to request the unpublished images needed by the tools.

| Script | Purpose |
|---|---|
| `label.py` | Browse a plant’s images and thumbnails under `cornn/<plant ID>/` and save tier labels to `labels.csv` with columns `folder,pred`. Saves progress as you go |
| `label_fresh.py` | Independently label three generalization datasets without seeing model predictions. Writes `return/type*_fresh_labels.csv` |
| `label_correct.py` | Review machine predictions and correct clear errors. Writes `return/type*_corrected_labels.csv` and comparison plots |
| `label_correct_single.py` | Single-dataset version of the correction tool. Defaults to `DJI_0029_clip` |

The annotation documentation counts emerged or elongating aerial roots. It says to ignore a tier with three or fewer visible roots and to infer a lower tier if only newly emerged upper roots can be seen and the lower region cannot be assessed. Labels are `layer-0`, `layer-1`, and `layer-2` for zero, one, and two or more tiers.

~~~bash
pip install PySide6 pandas matplotlib
python label.py
~~~

For fresh or corrected annotation, place plant-image folders in `data/type1/`, `data/type2/`, and `data/type3/`. Place `generalization_type1_predictions.csv`, `generalization_type2_predictions.csv`, and `generalization_type3_predictions.csv` in `machine_recognized/` for reference or plotting. The tools create `return/` for outputs. The single-dataset tool expects `machine_recognized/<dataset name>.csv`. See the [dataset structure guide](../02_data/STRUCTURE_EXAMPLE.md) for field definitions.

## 中文

本目录收录论文使用的人工标注工具（GUI 程序，按项目原始内容收录，
数据集命名与 `02_data/` 中收录的 CSV 文件名一致）。
工具所需的图像数据（`data/` 目录）为未发表素材，不随本仓库分发，
访问请与论文通讯作者联系。

### 工具清单

| 脚本 | 说明 |
|---|---|
| `label.py` | 逐株标注 GUI：浏览 `cornn/<植株编号>/` 目录的根区图（大图 + 缩略图），点击 layer-0/1/2 按钮写入 `labels.csv`（列：folder,pred）。自动跳到最小未标注植株，进度实时保存，支持跳转 |
| `label_fresh.py` | 独立标注任务：不参考机器识别结果，对三个泛化数据集依次独立判断；输出 `return/type*_fresh_labels.csv` |
| `label_correct.py` | 纠错标注任务：界面显示机器识别结果作参考，人工看图确认，仅对明显错误修改；输出 `return/type*_corrected_labels.csv`，并自动生成机器 vs 人工混淆矩阵等统计图（见 `../05_reproduction/figures/`） |
| `label_correct_single.py` | `label_correct.py` 的单数据集版（默认数据集 `DJI_0029_clip`，即跨地点视频） |

### 层级判定规则（与论文一致）

- **计层对象**：只计入已伸出茎部或正在向土壤生长的气生根
  （发育阶段 (c) 萌发、(d) 伸长）；仅处于诱导/起始阶段的不计。
- **规则一**：某层可见气生根少于或等于 3 根时忽略该层，不计入层数。
- **规则二**：若仅能在较高位置看到刚萌发型（c 型）气生根，
  而下层因光照或遮挡无法确认时，默认下方还存在一层正在生长的气生根
  （即默认还有一层）。
- 类别：`layer-0`（0 层）/ `layer-1`（1 层）/ `layer-2`（2 层及以上）。

### 运行说明

```
pip install PySide6 pandas matplotlib
python label.py              # 或其他工具
```

`label_fresh.py` / `label_correct.py` 期望的工作目录结构：

```
工作目录/
├── data/
│   ├── type1/               # 植株编号子目录
│   ├── type2/
│   └── type3/
├── machine_recognized/      # 机器预测 CSV（供参考/绘图）
│   ├── generalization_type1_predictions.csv
│   ├── generalization_type2_predictions.csv
│   └── generalization_type3_predictions.csv
└── return/                  # 输出目录（自动生成）
```

`label_correct_single.py` 期望的机器预测文件为
`machine_recognized/<数据集名>.csv`（如 `DJI_0029_clip.csv`）。

数据集结构与 CSV 字段对应见 `../02_data/STRUCTURE_EXAMPLE.md`。
