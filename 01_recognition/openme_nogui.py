#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
name:基于YOLOv10的图像目标检测程序（无GUI版本）
auther:liyize
date:2025/1/22
'''

import os
import cv2
import argparse
import torch
from functools import partial

# 修复PyTorch 2.6+的权重加载安全问题 - monkeypatch torch.load
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLOv10


def load_model(weights_path):
    """加载YOLOv10模型"""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")
    model = YOLOv10(weights_path)
    return model


def detect_image(model, image_path, output_path=None, conf=0.25, iou=0.45):
    """检测单张图像并保存结果"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")
    
    # 执行检测
    results = model(
        image_path,
        conf=conf,
        iou=iou
    )
    
    # 获取结果
    result = results[0]
    
    # 在图像上绘制检测结果
    img_array = result.plot()
    
    # 保存结果
    if output_path is None:
        # 自动生成输出文件名
        name, ext = os.path.splitext(image_path)
        output_path = f"{name}_result.jpg"
    
    cv2.imwrite(output_path, img_array)
    
    # 打印检测结果统计
    result_names = result.names
    result_nums = [0 for i in range(len(result_names))]
    cls_ids = list(result.boxes.cls.cpu().numpy())
    for cls_id in cls_ids:
        result_nums[int(cls_id)] += 1
    
    print(f"\n检测完成！结果已保存至: {output_path}")
    print("\n检测结果统计:")
    for idx_cls, cls_num in enumerate(result_nums):
        if cls_num > 0:
            print(f"  {result_names[idx_cls]}: {cls_num}")
    
    return result_nums, result_names


def main():
    parser = argparse.ArgumentParser(description='YOLOv10图像目标检测程序')
    parser.add_argument('--weights', '-w', type=str, 
                        default='runs/detect/train3/weights/last.pt',
                        help='模型权重文件路径')
    parser.add_argument('--source', '-s', type=str, 
                        default='',
                        help='待检测图片路径')
    parser.add_argument('--output', '-o', type=str, 
                        default=None,
                        help='输出图片路径')
    parser.add_argument('--conf', type=float, 
                        default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, 
                        default=0.45,
                        help='NMS IOU阈值')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("YOLOv10 图像目标检测程序")
    print("=" * 50)
    
    # 加载模型
    print(f"\n正在加载模型: {args.weights}")
    model = load_model(args.weights)
    print("模型加载成功！")
    
    # 如果没有指定图片，提示用户输入
    if not args.source:
        args.source = input("\n请输入待检测图片路径: ").strip().strip('"').strip("'")
    
    while not os.path.exists(args.source):
        print(f"文件不存在: {args.source}")
        args.source = input("请重新输入图片路径（或输入q退出）: ").strip().strip('"').strip("'")
        if args.source.lower() == 'q':
            print("程序已退出")
            return
    
    # 执行检测
    print(f"\n正在检测图片: {args.source}")
    detect_image(model, args.source, args.output, args.conf, args.iou)
    
    print("\n检测完成！")


if __name__ == "__main__":
    main()
