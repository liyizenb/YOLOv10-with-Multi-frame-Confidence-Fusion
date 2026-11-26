#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
name:基于YOLOv10的图像目标检测程序（多模型版本）
auther:liyize
date:2025/1/22
'''

import os
import cv2
import argparse
import torch
import csv
from functools import partial
from ultralytics import YOLOv10

# 修复PyTorch 2.6+的权重加载安全问题 - monkeypatch torch.load
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load


# 三个模型配置
MODELS_CONFIG = {
    'yolov10-n': 'runs/detect/train3/weights/last.pt',
    'yolov10-s': 'runs/detect/train/weights/last.pt',
    'yolov8-s': 'runs/detect/train4/weights/last.pt'
}


def calculate_iou(box1, box2):
    """计算两个框的IOU（Intersection over Union）"""
    # box格式: [x1, y1, x2, y2]
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def calculate_area_iou(box1, box2):
    """计算两个框的面积重合度（基于较小框的面积）"""
    # box格式: [x1, y1, x2, y2]
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    smaller_area = min(box1_area, box2_area)
    
    if smaller_area == 0:
        return 0.0
    
    return inter_area / smaller_area


def non_max_suppression_with_iou(boxes, scores, iou_threshold=0.8):
    """对同类标签的检测框进行NMS，基于面积重合度"""
    if len(boxes) == 0:
        return []
    
    # 按置信度降序排序
    indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
    keep = []
    suppressed = set()
    
    for i in indices:
        if i in suppressed:
            continue
        
        keep.append(i)
        
        # 抑制与当前框面积重合度超过阈值的同类框
        for j in indices:
            if j != i and j not in suppressed:
                if calculate_area_iou(boxes[i], boxes[j]) > iou_threshold:
                    suppressed.add(j)
    
    return keep


def filter_overlapping_boxes(result, iou_threshold=0.8):
    """过滤重叠的检测框，对面积重合度超过阈值的同类标签取置信度最高的保留"""
    try:
        boxes = result.boxes
        
        # 检查boxes是否为list（YOLOv8格式），如果是则不处理
        if boxes is None:
            return result
        
        if isinstance(boxes, list):
            # YOLOv8返回的是list，不进行过滤
            return result
        
        # 检查boxes长度
        if len(boxes) == 0:
            return result
        
        # 获取所有检测信息
        all_boxes = boxes.xyxy.cpu().numpy()
        all_scores = boxes.conf.cpu().numpy()
        all_cls = boxes.cls.cpu().numpy()
        
        # 按类别分组
        cls_to_indices = {}
        for idx, cls_id in enumerate(all_cls):
            cls_id = int(cls_id)
            if cls_id not in cls_to_indices:
                cls_to_indices[cls_id] = []
            cls_to_indices[cls_id].append(idx)
        
        # 对每个类别进行NMS
        keep_indices = []
        for cls_id, indices in cls_to_indices.items():
            if len(indices) == 1:
                keep_indices.extend(indices)
            else:
                cls_boxes = [all_boxes[i] for i in indices]
                cls_scores = [all_scores[i] for i in indices]
                cls_indices = [indices[i] for i in range(len(indices))]
                
                kept = non_max_suppression_with_iou(cls_boxes, cls_scores, iou_threshold)
                for idx in kept:
                    keep_indices.append(cls_indices[idx])
        
        keep_indices = sorted(set(keep_indices))
        
        # 不修改原始result，只记录过滤后的索引
        if len(keep_indices) < len(boxes):
            result._keep_indices = keep_indices
        
    except Exception as e:
        # 如果处理失败，返回原结果
        pass
    
    return result


def get_filtered_boxes(result):
    """获取过滤后的检测框索引"""
    if hasattr(result, '_keep_indices'):
        return result._keep_indices
    if len(result.boxes) == 0:
        return []
    return list(range(len(result.boxes)))


def load_model(weights_path, model_name):
    """加载模型"""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")
    
    if model_name == 'yolov8-s':
        # yolov8模型使用YOLO类
        from ultralytics import YOLO
        model = YOLO(weights_path)
    else:
        model = YOLOv10(weights_path)
    
    return model


def detect_image(model, model_name, image_path, output_path, conf=0.25, iou=0.45, apply_nms=True):
    """检测单张图像并保存结果"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")
    
    # 执行检测
    results = model(
        image_path,
        conf=conf,
        iou=iou
    )
    
    # 获取结果 - 兼容YOLOv8和YOLOv10
    if isinstance(results, list):
        result = results[0]
    else:
        result = results
    
    # 确保result有boxes属性
    if not hasattr(result, 'boxes'):
        # 如果result没有boxes属性，尝试使用原图绘制
        try:
            img_array = result.plot()
            cv2.imwrite(output_path, img_array)
        except:
            img = cv2.imread(image_path)
            cv2.imwrite(output_path, img)
        return 0, 0
    
    # 应用NMS过滤重叠框
    if apply_nms:
        result = filter_overlapping_boxes(result, iou_threshold=0.8)
    
    # 在图像上绘制检测结果
    img_array = result.plot()
    
    # 确保img_array是numpy数组
    if isinstance(img_array, list):
        img_array = img_array[0] if len(img_array) > 0 else None
    if img_array is not None and not isinstance(img_array, dict):
        try:
            cv2.imwrite(output_path, img_array)
        except:
            img = cv2.imread(image_path)
            cv2.imwrite(output_path, img)
    else:
        img = cv2.imread(image_path)
        cv2.imwrite(output_path, img)
    
    # 统计玉米检测数量（类别ID为3）和总框数
    corn_count = 0
    total_boxes = 0
    
    try:
        boxes = result.boxes
        
        # 如果boxes是list（YOLOv8格式），进行处理
        if isinstance(boxes, list):
            total_boxes = len(boxes) if boxes else 0
            # 尝试从list中提取类别信息
            try:
                for box in boxes:
                    if hasattr(box, 'cls'):
                        cls_id = int(box.cls)
                        if cls_id == 3:
                            corn_count += 1
                    elif isinstance(box, dict) and 'cls' in box:
                        cls_id = int(box['cls'])
                        if cls_id == 3:
                            corn_count += 1
            except:
                # 如果提取失败，假设所有检测都是玉米
                corn_count = total_boxes
        else:
            # 标准Boxes对象处理
            if boxes is not None and hasattr(boxes, '__len__') and len(boxes) > 0:
                total_boxes = len(boxes)
                
                # 获取过滤后的框索引
                keep_indices = get_filtered_boxes(result)
                
                # 获取类别信息
                try:
                    all_cls = boxes.cls
                    if hasattr(all_cls, 'cpu'):
                        all_cls = all_cls.cpu().numpy()
                    elif hasattr(all_cls, 'numpy'):
                        all_cls = all_cls.numpy()
                    
                    if keep_indices and len(keep_indices) < len(all_cls):
                        all_cls = all_cls[keep_indices]
                    corn_count = int(sum(1 for cls_id in all_cls if int(cls_id) == 3))
                except:
                    corn_count = total_boxes
    except Exception as e:
        # 如果获取失败，返回0
        pass
    
    return corn_count, total_boxes


def process_images_with_model(model, model_name, input_dir, output_dir, conf=0.25, iou=0.45):
    """使用指定模型处理目录中的所有图片"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for filename in os.listdir(input_dir):
        ext = os.path.splitext(filename)[1].lower()
        if ext in image_extensions:
            image_files.append(filename)
    
    image_files.sort()
    
    if not image_files:
        print(f"  警告: 在 {input_dir} 中未找到图片文件")
        return {}
    
    print(f"\n{'=' * 50}")
    print(f"模型: {model_name}")
    print(f"待处理图片数量: {len(image_files)}")
    print(f"{'=' * 50}")
    
    corn_counts = {}
    total_corn = 0
    total_detections = 0
    
    for i, filename in enumerate(image_files):
        image_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        print(f"[{i+1}/{len(image_files)}] 正在处理: {filename}", end='')
        
        try:
            corn_count, total_count = detect_image(
                model, model_name, image_path, output_path, conf, iou
            )
            corn_counts[filename] = corn_count
            total_corn += corn_count
            total_detections += total_count
            print(f" -> 玉米框: {corn_count}, 总框: {total_count}")
        except Exception as e:
            print(f" -> 错误: {str(e)}")
            corn_counts[filename] = -1
    
    print(f"\n{model_name} 检测完成!")
    print(f"  玉米检测总数: {total_corn}")
    print(f"  检测结果保存在: {output_dir}")
    
    return corn_counts


def save_csv_results(corn_counts_dict, output_path):
    """保存检测结果到CSV文件"""
    # corn_counts_dict: {model_name: {filename: corn_count}}
    
    if not corn_counts_dict:
        print("警告: 没有检测结果数据")
        return
    
    # 获取所有文件名
    all_filenames = set()
    for model_name, model_counts in corn_counts_dict.items():
        if isinstance(model_counts, dict):
            all_filenames.update(model_counts.keys())
        else:
            print(f"警告: {model_name} 的检测结果格式异常")
    
    if not all_filenames:
        print("警告: 没有有效的文件名")
        return
    
    all_filenames = sorted(all_filenames)
    
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        
        # 写入表头
        header = ['文件名'] + list(corn_counts_dict.keys())
        writer.writerow(header)
        
        # 写入数据
        for filename in all_filenames:
            row = [os.path.splitext(filename)[0]]  # 去掉扩展名
            for model_name in corn_counts_dict.keys():
                model_counts = corn_counts_dict[model_name]
                if isinstance(model_counts, dict):
                    count = model_counts.get(filename, 'N/A')
                else:
                    count = 'N/A'
                row.append(count)
            writer.writerow(row)
    
    print(f"\nCSV结果已保存至: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='YOLOv10多模型图像目标检测程序')
    parser.add_argument('--input', '-i', type=str, 
                        default=r"D:\C-copy\desktop\zhuanli\selectedvideo\frames_selected_time",
                        help='待检测图片文件夹路径')
    parser.add_argument('--output', '-o', type=str, 
                        default=r"D:\C-copy\desktop\zhuanli\selectedvideo",
                        help='输出文件夹路径')
    parser.add_argument('--conf', type=float, 
                        default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, 
                        default=0.45,
                        help='NMS IOU阈值')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("YOLOv10/YOLOv8 多模型图像目标检测程序")
    print("=" * 60)
    
    # 检查输入目录
    if not os.path.exists(args.input):
        print(f"错误: 输入目录不存在: {args.input}")
        return
    
    # 获取输入目录中的图片数量
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_count = 0
    for filename in os.listdir(args.input):
        ext = os.path.splitext(filename)[1].lower()
        if ext in image_extensions:
            image_count += 1
    
    print(f"\n输入目录: {args.input}")
    print(f"输出目录: {args.output}")
    print(f"找到图片数量: {image_count}")
    print(f"置信度阈值: {args.conf}")
    print(f"IOU阈值: {args.iou}")
    print(f"将使用 {len(MODELS_CONFIG)} 个模型进行检测")
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 存储所有模型的玉米检测数量
    all_corn_counts = {}
    
    # 依次加载每个模型并处理图片
    for model_name, weights_path in MODELS_CONFIG.items():
        print(f"\n正在加载模型: {model_name}")
        print(f"权重文件: {weights_path}")
        
        try:
            model = load_model(weights_path, model_name)
            print(f"{model_name} 模型加载成功!")
        except Exception as e:
            print(f"{model_name} 模型加载失败: {str(e)}")
            continue
        
        # 创建模型输出目录
        model_output_dir = os.path.join(args.output, model_name)
        
        # 处理图片
        corn_counts = process_images_with_model(
            model, model_name, args.input, model_output_dir, 
            args.conf, args.iou
        )
        
        all_corn_counts[model_name] = corn_counts
        
        print(f"\n{model_name} 处理完成!")
    
    # 保存CSV结果
    csv_output_path = os.path.join(args.output, 'corn_detection_results.csv')
    save_csv_results(all_corn_counts, csv_output_path)
    
    print("\n" + "=" * 60)
    print("所有模型检测完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
