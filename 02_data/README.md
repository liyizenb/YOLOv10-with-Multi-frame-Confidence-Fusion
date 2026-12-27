# 02_data — 论文数值数据

[English](#english) · [中文](#中文)

## English

This directory contains the CSV data distributed with the paper. [DATA_MANIFEST.csv](DATA_MANIFEST.csv) lists MD5 checksums, byte counts, row counts, and descriptions.

| File or directory | Contents |
|---|---|
| `ground_truth_annotator1.csv`, `ground_truth_annotator2.csv` | Tier labels for 2,142 plants per annotator. The analyses use Annotator 1 as the reference for the confusion matrices and McNemar test |
| `oamf_predictions.csv`, `dcs_predictions.csv` | Predictions on the 2,142 plants. Reported κ values are 0.64 and 0.34, respectively |
| `generalization_type1_predictions.csv` | Predictions for 78 plants, corresponding to paper Type 2 |
| `generalization_type2_predictions.csv` | Predictions for 101 plants |
| `generalization_type3_predictions.csv` | Predictions for 132 plants, corresponding to paper Type 1 |
| `annotation/annotator1/`, `annotation/annotator2/` | Corrected and independent annotation CSVs. For Annotator 1, independent labels are available for source type1 |
| `STRUCTURE_EXAMPLE.md` | Dataset directory structure, naming rules, and CSV mapping |

The `folder` column identifies the plant folder under `cornn/`. The `pred` column contains tier labels, with `?` marking unlabelled entries. `L0/L1/L2` are weighted OAMF scores. `S0/S1/S2` are unweighted DCS sums. `img_count` is the number of root-region images for that plant.

The OAMF and DCS CSVs come from the fusion scripts in [01_recognition](../01_recognition/), which sort records numerically by `folder` before saving. The corrected and independent label CSVs come from [03_annotation](../03_annotation/).

See the [root README](../README.md) for the list of analyses whose original records are unavailable. Contact the corresponding authors for access to the underlying images or videos.

## 中文

本目录收录构成论文数值的全部 CSV 文本数据。所有文件的 md5 见
`DATA_MANIFEST.csv`。不含任何图像、视频或权重。

| 文件 | 内容 |
|---|---|
| `ground_truth_annotator1.csv` | 2142 株人工真值层级（标注员1），论文混淆矩阵 / McNemar 的真值侧 |
| `ground_truth_annotator2.csv` | 2142 株人工真值层级（标注员2） |
| `oamf_predictions.csv` | OAMF 融合策略植株级预测（2142 株）→ 论文 κ=0.64 |
| `dcs_predictions.csv` | DCS 消融策略植株级预测（2142 株）→ 论文 κ=0.34 |
| `generalization_type1_predictions.csv` | 泛化实验机器预测（78 株，对应论文 Type 2 行） |
| `generalization_type2_predictions.csv` | 泛化实验机器预测（101 株） |
| `generalization_type3_predictions.csv` | 泛化实验机器预测（132 株，对应论文 Type 1 行） |
| `annotation/annotator1/` | 标注员1 对三个泛化数据集的纠错标注（corrected）与独立标注（fresh，仅 type1） |
| `annotation/annotator2/` | 标注员2 的纠错标注与独立标注 |
| `DATA_MANIFEST.csv` | 全部数据文件的 md5 / 字节数 / 行数 / 说明 |
| `STRUCTURE_EXAMPLE.md` | 图像数据集目录结构、命名规则与 CSV 对应关系的纯文本说明 |

### 字段说明

- `folder`：植株编号，对应图像数据集 `cornn/<植株编号>/` 目录名
- `pred`：层级标签（layer-0 / layer-1 / layer-2；`?` 为未标注占位）
- `L0/L1/L2`：OAMF 遮挡加权跨帧聚合置信度；`S0/S1/S2`：DCS 直接求和
- `img_count`：该植株的根区图数量

### 与生成脚本的对应

预测 CSV 由 `01_recognition/` 的融合推理脚本直接生成（脚本内已按
`folder` 数字升序排列后再保存，无需单独的排序步骤）：

- `oamf_predictions.csv` ← `fusion_inference_huizong.py` / `fusion_inference_huizong_fast.py`
- `dcs_predictions.csv` ← `fusion_inference_ablation_no_weight.py` / `fusion_inference_dcs.py`

人工标注 CSV 由 `03_annotation/` 的标注工具生成（`type*_corrected_labels.csv`、
`type*_fresh_labels.csv`）。

### 留白说明

论文 Tab. yolo_comp（计数）、Tab. field_validation（75 株田间一致性）、
Tab. accuracy（344 个植株实例的多模型对比）、Tab. inference（效率基准）以及
Tab. cross_location Type 3 行（不同地点，128 株）的逐株/逐帧
原始记录不在数据源内，本仓库如实留白，不提供任何反推或重构数据。

原始图像与视频为未发表素材，不随本仓库分发，访问请与论文通讯作者联系。
