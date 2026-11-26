#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
复现论文「消融实验」两幅混淆矩阵（Fig. ConfusionMatrix1 / ConfusionMatrix2）
与 Cohen's kappa：
  - OAMF（遮挡感知多帧融合）: oamf_predictions.csv
  - DCS （直接置信度求和）  : dcs_predictions.csv
真值: ground_truth_annotator1.csv（2142 株人工标注）
论文数值: OAMF kappa = 0.64, DCS kappa = 0.34 (N = 2142)

用法（在仓库根目录）:
  python 05_reproduction/reproduce_confusion_kappa.py

脚本只读 02_data 下的 CSV，计算并打印；图片输出到
05_reproduction/figures/generated/。
'''
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "02_data"
FIG_DIR = HERE / "figures" / "generated"
LABELS = ["layer-0", "layer-1", "layer-2"]

PAIRS = [
    ("OAMF (occlusion-aware multi-frame fusion)", "oamf_predictions.csv"),
    ("DCS (direct confidence summation)", "dcs_predictions.csv"),
]


def load_pair(pred_csv: str):
    pred = pd.read_csv(DATA / pred_csv)[["folder", "pred"]]
    truth = pd.read_csv(DATA / "ground_truth_annotator1.csv")[["folder", "pred"]]
    pred["pred"] = pred["pred"].astype(str).str.strip()
    truth["pred"] = truth["pred"].astype(str).str.strip()
    merged = truth.merge(pred, on="folder", suffixes=("_true", "_pred"))
    return merged["pred_true"], merged["pred_pred"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    for title, csv_name in PAIRS:
        y_true, y_pred = load_pair(csv_name)
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        kappa = cohen_kappa_score(y_true, y_pred)
        acc = (y_true == y_pred).mean()

        print("=" * 56)
        print(f"策略: {title}")
        print(f"数据: {csv_name}  vs  ground_truth_annotator1.csv")
        print(f"样本数 N = {len(y_true)}")
        print("-" * 56)
        print("混淆矩阵（行=真值, 列=预测）:")
        header = "        " + "".join(f"{c:>10s}" for c in LABELS)
        print(header)
        for i, row in enumerate(cm):
            print(f"{LABELS[i]:>8s}" + "".join(f"{v:>10d}" for v in row))
        print("-" * 56)
        print(f"Cohen's kappa = {kappa:.4f}")
        print(f"总体一致率    = {acc:.4%}")

        fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.invert_yaxis()
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        strategy = title.split(" (")[0]
        ax.set_title(f"Confusion Matrix ({strategy})\nN = {len(y_true)}, Cohen's kappa = {kappa:.2f}")
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
        fig.colorbar(im)
        fig.tight_layout()
        out = FIG_DIR / f"confusion_matrix_{strategy.lower()}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"图已保存: {out.relative_to(HERE.parent)}")

    print("=" * 56)
    print("论文对应数值: OAMF kappa = 0.64, DCS kappa = 0.34 (N = 2142)")


if __name__ == "__main__":
    main()
