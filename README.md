# YOLOv10 with Multi-frame Confidence Fusion

[English](#english) · [中文](#中文)

## English

This repository contains the code and CSV data accompanying **Phenotyping maize aerial root tiers from field video using occlusion-aware multi-frame fusion**. The workflow uses YOLOv10-n for plant detection, ByteTrack for tracking, root-region cropping, EfficientNet-B3 for single-frame tier classification, and occlusion-aware multi-frame fusion (OAMF) to assign a tier to each tracked plant.

### Repository layout

| Directory | Contents |
|---|---|
| [01_recognition](01_recognition/) | Detection, tracking, training, fusion inference, and four model weights used in the study |
| [02_data](02_data/) | Reference labels, model predictions, annotator labels, file manifest, and dataset structure |
| [03_annotation](03_annotation/) | Per-plant, independent, and correction annotation tools |
| [04_statistics](04_statistics/) | Exact McNemar test and contingency-table plotting |
| [05_reproduction](05_reproduction/) | Confusion matrices, Cohen’s κ, and generalization analysis |

### What can be reproduced

| Analysis | Reported result | Inputs in `02_data/` | Script |
|---|---|---|---|
| OAMF confusion matrix | N = 2,142, κ = 0.64 | `oamf_predictions.csv`, `ground_truth_annotator1.csv` | `05_reproduction/reproduce_confusion_kappa.py` |
| DCS confusion matrix | N = 2,142, κ = 0.34 | `dcs_predictions.csv`, `ground_truth_annotator1.csv` | `05_reproduction/reproduce_confusion_kappa.py` |
| Exact McNemar test | 118 DCS-only correct, 436 OAMF-only correct, P = 7.75 × 10⁻⁴⁴ | The three CSVs above | `04_statistics/calculate_mcnemar.py` |
| Generalization, paper Type 1 | 94.7% and 90.2% against the two annotators, n = 132 | `generalization_type3_predictions.csv`, `annotation/annotator{1,2}/type3_corrected_labels.csv` | `05_reproduction/reproduce_generalization.py` |
| Generalization, paper Type 2 | 87.2% and 92.3%, n = 78 | `generalization_type1_predictions.csv`, `annotation/annotator{1,2}/type1_corrected_labels.csv` | `05_reproduction/reproduce_generalization.py` |

The generalization script also generates the corresponding confusion matrices. The source dataset names differ from the paper’s labels. Source `type3` maps to paper Type 1, and source `type1` maps to paper Type 2.

The source records are unavailable for the 2,305-plant counting comparison, the 75-plant field annotation comparison, per-model predictions for the 344 sampled plant instances, the timing benchmark, the different-location Type 3 comparison with 128 plants, and the original video inventory. The repository contains no reconstructed records for these items.

### Quick start

Use Python 3.10+ and run these commands from the repository root.

~~~bash
pip install -r requirements.txt
python 05_reproduction/reproduce_confusion_kappa.py
cd 02_data && python ../04_statistics/calculate_mcnemar.py && cd ..
python 05_reproduction/reproduce_generalization.py
~~~

The McNemar script expects to run inside `02_data/`. The confusion-matrix script writes figures to `05_reproduction/figures/generated/`. Refer to each directory README for details.

### Data availability

The included experimental data are CSV files. See [the data manifest](02_data/DATA_MANIFEST.csv) for the inventory and MD5 checksums. Contact the corresponding authors to request access to the original videos, root-region images, or detection images. Install Ultralytics through `requirements.txt` or install the official YOLOv10 repository separately with `pip install -e .`.

## 中文

本仓库是论文 **_Phenotyping maize aerial root tiers from field video using occlusion-aware multi-frame fusion_** 的配套代码与数据仓库，
供查阅论文的科研人员对照论文中的表与图，核对数值来源并复现统计结果。

论文提出了一套基于地面机器人多视角视频的玉米气生根层级（aerial root
tier）自动识别流水线：YOLOv10-n 植株检测与 ByteTrack 跟踪 → 根区裁剪 →
EfficientNet-B3 单帧层级分类 → 遮挡感知多帧融合（OAMF, Occlusion-Aware
Multi-Frame Fusion）植株级决策。

### 处理链路与目录导航

```
采集视频 → 检测/跟踪 → 根区裁剪 → 单帧分类 → 多帧融合(OAMF) → 人工标注 → 统计检验 → 复现
            └──────────── 01_recognition ────────────┘   03_annotation  04_statistics  05_reproduction
                                        02_data（贯穿全链路的 CSV 数据）
```

| 目录 | 内容 |
|---|---|
| `01_recognition/` | 检测、跟踪、训练与融合推理的全部项目自写脚本 + 4 个论文所用模型权重 |
| `02_data/` | 构成论文数值的全部 CSV（真值标注、模型预测、人工标注），含 md5 清单与数据集结构说明 |
| `03_annotation/` | 人工标注工具（逐株标注 GUI、独立标注、纠错标注） |
| `04_statistics/` | 统计分析脚本（McNemar 精确检验、列联表绘图）及其生成图表 |
| `05_reproduction/` | 面向读者的最小复现脚本集（混淆矩阵 / Cohen's κ / 泛化实验）与生成图 |

### 论文表图 ↔ 数据文件 ↔ 脚本 对照

#### 可由仓库数据完整复现

| 论文表/图 | 论文数值 | 数据文件（02_data/） | 脚本 |
|---|---|---|---|
| Fig. ConfusionMatrix1（OAMF 混淆矩阵） | N=2142，Cohen's κ=0.64 | `oamf_predictions.csv` + `ground_truth_annotator1.csv` | `05_reproduction/reproduce_confusion_kappa.py` |
| Fig. ConfusionMatrix2（DCS 混淆矩阵） | N=2142，Cohen's κ=0.34 | `dcs_predictions.csv` + `ground_truth_annotator1.csv` | `05_reproduction/reproduce_confusion_kappa.py` |
| Fig. McNemar（列联表） | b=118（退步）、c=436（进步）、p=7.75×10⁻⁴⁴ | 同上三个 CSV | `04_statistics/calculate_mcnemar.py` |
| Tab. cross_location Type 1 行 | 94.7% / 90.2%（n=132） | `generalization_type3_predictions.csv` + `annotation/annotator{1,2}/type3_corrected_labels.csv` | `05_reproduction/reproduce_generalization.py` |
| Tab. cross_location Type 2 行 | 87.2% / 92.3%（n=78） | `generalization_type1_predictions.csv` + `annotation/annotator{1,2}/type1_corrected_labels.csv` | `05_reproduction/reproduce_generalization.py` |
| Fig. growth_stage_results 中 d–f / g–i 混淆矩阵 | 同上两行 | 同上 | `05_reproduction/reproduce_generalization.py` |

> 注：源数据内部的 `type1/2/3` 命名与论文表中的 Type 编号不一致。
> 经数值核对：132 株数据集（源内名为 `type3`）对应论文 Type 1 行；
> 78 株数据集（源内名为 `type1`）对应论文 Type 2 行。

#### 原始记录未随数据源提供（本仓库留白，不反推补齐）

以下论文项的逐株/逐帧原始记录不在数据源内，本仓库如实留白，
不提供任何由图表反推或重构的数据：

- Tab. yolo_comp（植株计数对比，2305 株）：逐帧计数原始记录
- Tab. field_validation（75 株田间标注一致性）：逐株三源（田间/标注员1/标注员2）层级记录
- Tab. accuracy（344 个植株实例的多模型对比）：各模型逐实例预测记录
- Tab. inference（推理效率基准）：计时原始记录
- Tab. cross_location Type 3 行（不同地点，n=128）：机器与人工逐株层级记录
- Fig. dataset_structure（数据集结构统计）：原始视频清单

### 如何运行

环境：Python 3.10+，依赖见 `requirements.txt`。

```bash
pip install -r requirements.txt

# 1. 消融实验混淆矩阵 + Cohen's kappa（对应 Fig. ConfusionMatrix1/2）
python 05_reproduction/reproduce_confusion_kappa.py

# 2. McNemar 精确检验（对应 Fig. McNemar；需在 02_data 目录下运行，
#    脚本按原样收录、使用相对文件名）
cd 02_data && python ../04_statistics/calculate_mcnemar.py && cd ..

# 3. 泛化实验逐数据集准确率与混淆矩阵（对应 Tab. cross_location 与
#    Fig. growth_stage_results）
python 05_reproduction/reproduce_generalization.py
```

所有统计脚本只读 `02_data/` 下的 CSV，计算并打印结果；
`reproduce_confusion_kappa.py` 会把混淆矩阵图保存到
`05_reproduction/figures/generated/`。

各目录的详细说明见各目录内的 `README.md`。

### 数据可得性声明

本仓库收录的全部数据均为 CSV 文本（清单与 md5 见 `02_data/DATA_MANIFEST.csv`）。
原始视频、逐株根区图像与检测数据集图像均为未发表素材，
**不随本仓库分发，访问请与论文通讯作者联系**。

YOLOv10 / ultralytics 官方框架不随本仓库整包分发，
通过 `requirements.txt` 中的依赖声明引用（`pip install ultralytics` 或
安装官方 YOLOv10 仓库后 `pip install -e .`）。
