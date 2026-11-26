#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
复现论文「泛化实验」（Tab. cross_location / Fig. growth_stage_results）中
数据可得的行：三种视频片段（type1 / type2 / type3 数据集）上，
机器预测分别与两位独立标注员的纠错标注对比。

数据（02_data/）:
  机器预测 : generalization_type1_predictions.csv (78 株),
             generalization_type2_predictions.csv (101 株),
             generalization_type3_predictions.csv (132 株)
  标注员 1 : annotation/annotator1/type*_corrected_labels.csv
  标注员 2 : annotation/annotator2/type*_corrected_labels.csv

注意:
  * 源数据内部命名（type1/2/3）与论文表中的 Type 编号并非一一对应。
    经数值核对: 132 株数据集对应论文 Type 1 行（94.7 / 90.2），
               78 株数据集对应论文 Type 2 行（87.2 / 92.3）。
  * 论文 Type 3（不同地点, 128 株）的原始数据未随数据源提供，留白。

用法（在仓库根目录）:
  python 05_reproduction/reproduce_generalization.py
'''
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "02_data"
LABELS = ["layer-0", "layer-1", "layer-2"]
DATASETS = {
    "type1": 78,
    "type2": 101,
    "type3": 132,
}
ANNOTATORS = {
    "标注员1": DATA / "annotation" / "annotator1",
    "标注员2": DATA / "annotation" / "annotator2",
}


def evaluate(pred_csv: Path, label_csv: Path):
    pred = pd.read_csv(pred_csv)[["folder", "pred"]]
    label = pd.read_csv(label_csv)[["folder", "pred"]]
    pred["pred"] = pred["pred"].astype(str).str.strip()
    label["pred"] = label["pred"].astype(str).str.strip()
    merged = label.merge(pred, on="folder", suffixes=("_true", "_pred"))
    merged = merged[merged["pred_true"] != "?"]  # 剔除未标注占位
    cm = confusion_matrix(merged["pred_true"], merged["pred_pred"], labels=LABELS)
    acc = (merged["pred_true"] == merged["pred_pred"]).mean() * 100
    return merged, cm, acc


def main():
    print("=" * 64)
    print("泛化实验：机器预测 vs 两位标注员（纠错标注 corrected_labels）")
    print("=" * 64)
    for ds, n_expected in DATASETS.items():
        pred_csv = DATA / f"generalization_{ds}_predictions.csv"
        if not pred_csv.exists():
            print(f"\n[{ds}] 机器预测缺失: {pred_csv.name}")
            continue
        for who, base in ANNOTATORS.items():
            label_csv = base / f"{ds}_corrected_labels.csv"
            if not label_csv.exists():
                print(f"\n[{ds}] {who} 标注缺失: {label_csv.name}")
                continue
            merged, cm, acc = evaluate(pred_csv, label_csv)
            print(f"\n[{ds}] {who}  N = {len(merged)}（源数据集 {n_expected} 株）  准确率 = {acc:.1f}%")
            print("  混淆矩阵（行=人工标注, 列=机器预测）:")
            for i, row_name in enumerate(LABELS):
                print(f"    {row_name:>8s}" + "".join(f"{v:>8d}" for v in cm[i]))

    print("\n" + "=" * 64)
    print("论文 Tab. cross_location 参考值:")
    print("  Type 1 (拔节期,   n=132): Model vs 标注员1 = 94.7%, vs 标注员2 = 90.2%")
    print("  Type 2 (抽雄前,   n=78) : Model vs 标注员1 = 87.2%, vs 标注员2 = 92.3%")
    print("  Type 3 (不同地点, n=128): 人工标注未随数据源提供，留白")
    print("数值对应关系: 源 type3 数据集(132 株) ↔ 论文 Type 1 行;")
    print("              源 type1 数据集(78 株)  ↔ 论文 Type 2 行。")


if __name__ == "__main__":
    main()
