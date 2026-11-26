#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
name:YOLOv8 训练脚本
description:基于YOLOv8的目标检测模型训练程序
'''

import torch

# 修复PyTorch 2.6+的权重加载安全问题 - monkeypatch torch.load
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLO


if __name__ == '__main__':
    # 加载预训练模型
    model = YOLO('D:/Coding/python/yolov10-main/yolov8n.pt')
    
    # 开始训练 - 参数与YOLOv10保持一致
    results = model.train(
        data='D:/Coding/python/yolov10-main/yolov10-main/ultralytics/cfg/datasets/VOC.yaml',
        epochs=50,                    # 训练轮数
        batch=8,                     # 批次大小
        imgsz=640,                   # 输入图像大小
        workers=2,                   # 数据加载线程数
        device=[0,],                 # GPU设备
        mosaic=False,                # 关闭马赛克增强（与YOLOv10一致）
        amp=True,                    # 混合精度训练
        seed=0                       # 随机种子
    )
    
    print("\n训练完成！")
    print(f"模型保存位置: runs/detect/train_yolov8_1/weights/")
