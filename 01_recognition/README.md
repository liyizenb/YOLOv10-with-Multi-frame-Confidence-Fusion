# 01_recognition — 识别模块（检测 / 跟踪 / 分类 / 融合）

[English](#english) · [中文](#中文)

## English

This directory contains the recognition scripts and four model weight files used in the study. Fusion scripts sort the output by numeric plant ID before saving the CSV files documented in [02_data](../02_data/).

| Script | Purpose |
|---|---|
| `openme_nogui.py` | Command-line YOLOv10 inference on one image |
| `multi_model_detect.py` | Compare YOLOv10-n, YOLOv10-s, and YOLOv8-s for the detection component of the counting and accuracy comparisons |
| `declear.py` | Resize 1920 × 1080 training images to 416 pixels wide |
| `train.py` | Train YOLOv10-n on VOC-format data for 50 epochs |
| `train_yolov8.py` | Train the YOLOv8-s comparison model with matching settings |
| `train_classifier.py` (formerly `jubushibie.py`) | Train the EfficientNet-B3 classifier for tiers 0, 1, and 2 plus occlusion |
| `train_classifier_balanced.py` (formerly `jubushibie_balanced.py`) | Train with a class-weighted loss |
| `fusion_inference_huizong.py` (formerly `huizong.py`) | Apply OAMF using one minus the occlusion probability as the frame weight. Writes `oamf_predictions.csv` |
| `fusion_inference_huizong_fast.py` (formerly `huizong_fast.py`) | GPU-batched OAMF inference. Writes `oamf_predictions.csv` |
| `fusion_inference_dcs.py` (formerly `huizong_fast_simple.py`) | Sum the three tier scores without weighting. Writes `dcs_predictions.csv` |
| `fusion_inference_ablation_no_weight.py` (formerly `huizong-no_sum.py`) | Run the ablation without occlusion weighting. Writes `dcs_predictions.csv` |
| `predict_single_image.py` (formerly `yanzheng.py`) | Print the four confidence scores for one image |

The `weights/` directory contains `yolov10n_detector_last.pt` (from `runs/detect/train3/weights/last.pt`), `yolov10s_detector_last.pt` (from `runs/detect/train/weights/last.pt`), `yolov8s_detector_last.pt` (from `runs/detect/train4/weights/last.pt`), and `corn_root_classifier.pth` (the EfficientNet-B3 classifier used for fusion inference).

The scripts retain the original working paths. To run training or inference, supply the video frames and the [`cornn/` plant directory structure](../02_data/STRUCTURE_EXAMPLE.md), and adjust paths for your machine. Contact the corresponding authors to request the unpublished images or videos. The official YOLOv10 and Ultralytics frameworks are external dependencies.

## 中文

本目录收录论文流水线的识别侧项目自写脚本与论文所用的 4 个模型权重。
脚本按项目原始内容收录，仅做了两类整理：目录归位与重命名；
融合推理脚本将「按植株编号排序」并入保存步骤（原为独立排序脚本），
输出文件名与 `02_data/` 中收录的数据文件一致。

### 脚本清单

#### 检测与跟踪
| 脚本 | 说明 |
|---|---|
| `openme_nogui.py` | 单图检测命令行程序（YOLOv10 推理，无界面） |
| `multi_model_detect.py` | 多模型对比检测（YOLOv10-n / YOLOv10-s / YOLOv8-s），对应论文 Tab. yolo_comp 与 Tab. accuracy 的检测侧 |
| `declear.py` | 训练图像分辨率预处理（1920×1080 → 416 宽） |
| `train.py` | YOLOv10-n 检测器训练（VOC 格式数据，50 epoch） |
| `train_yolov8.py` | YOLOv8-s 对比模型训练（参数与 YOLOv10 一致） |

#### 单帧分类与多帧融合
| 脚本 | 说明 |
|---|---|
| `train_classifier.py`（原 `jubushibie.py`） | EfficientNet-B3 单帧层级分类器训练（4 类：layer-0/1/2 + obscured） |
| `train_classifier_balanced.py`（原 `jubushibie_balanced.py`） | 类别加权损失训练变体 |
| `fusion_inference_huizong.py`（原 `huizong.py`） | OAMF 融合推理：逐帧置信度按 (1−遮挡概率) 加权求和，输出 `oamf_predictions.csv` |
| `fusion_inference_huizong_fast.py`（原 `huizong_fast.py`） | OAMF 融合推理（GPU 批量加速版），输出 `oamf_predictions.csv` |
| `fusion_inference_dcs.py`（原 `huizong_fast_simple.py`） | DCS 对照策略：前三类置信度直接累加（不加权），输出 `dcs_predictions.csv` |
| `fusion_inference_ablation_no_weight.py`（原 `huizong-no_sum.py`） | 消融版：去除遮挡加权，输出 `dcs_predictions.csv`（对应论文 DCS 结果） |
| `predict_single_image.py`（原 `yanzheng.py`） | 单图预测检查（打印四类置信度） |

### 权重（weights/）

| 文件 | 来源 | 用途 |
|---|---|---|
| `yolov10n_detector_last.pt` | 训练输出 `runs/detect/train3/weights/last.pt` | YOLOv10-n 植株检测器（`multi_model_detect.py` 中 'yolov10-n'） |
| `yolov10s_detector_last.pt` | 训练输出 `runs/detect/train/weights/last.pt` | YOLOv10-s 植株检测器（`multi_model_detect.py` 中 'yolov10-s'） |
| `yolov8s_detector_last.pt` | 训练输出 `runs/detect/train4/weights/last.pt` | YOLOv8-s 对比检测器（`multi_model_detect.py` 中 'yolov8-s'） |
| `corn_root_classifier.pth` | 分类器训练输出 | EfficientNet-B3 单帧层级分类器（各融合推理脚本加载） |

### 运行说明

- 脚本内路径为项目原始工作路径；复现训练/推理需自备视频帧图像
  与 `cornn/` 式植株目录结构（见 `../02_data/STRUCTURE_EXAMPLE.md`）。
  原始视频与图像为未发表素材，不随本仓库分发，访问请与论文通讯作者联系。
- YOLOv10 / ultralytics 官方框架通过依赖声明引用，不随本仓库分发。
