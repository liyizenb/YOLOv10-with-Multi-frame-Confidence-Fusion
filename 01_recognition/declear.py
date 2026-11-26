import os
import cv2

# 设置路径
images_path = "VOC/images"  # 原始照片所在的主文件夹路径
labels_path = "VOC/labels"  # 原始标签所在的主文件夹路径
output_images_path = "VOC_declear/images"  # 输出照片文件夹路径
output_labels_path = "VOC_declear/labels"  # 输出标签文件夹路径

# 确保输出文件夹存在
os.makedirs(output_images_path, exist_ok=True)
os.makedirs(output_labels_path, exist_ok=True)

# 原始分辨率和目标分辨率
original_width, original_height = 1920, 1080
declear_size=416
new_width, new_height = declear_size, int(declear_size/1920*1080)  # 目标分辨率（常用 YOLO 模型输入）

# 遍历子文件夹
for root, _, files in os.walk(images_path):
    for image_file in files:
        if image_file.endswith((".jpg", ".png")):  # 检查图片格式
            # 处理图片
            img_path = os.path.join(root, image_file)
            img = cv2.imread(img_path)

            # 确保图片分辨率正确
            if img.shape[1] != original_width or img.shape[0] != original_height:
                print(f"警告: 图片 {img_path} 分辨率不为 1920x1080，跳过处理。")
                continue

            # 调整图片分辨率
            resized_img = cv2.resize(img, (new_width, new_height))

            # 生成对应的输出路径（保留子文件夹结构）
            relative_path = os.path.relpath(root, images_path)
            output_image_dir = os.path.join(output_images_path, relative_path)
            os.makedirs(output_image_dir, exist_ok=True)

            output_image_path = os.path.join(output_image_dir, image_file)
            cv2.imwrite(output_image_path, resized_img)

            # 处理对应的标签
            label_file = image_file.replace(".jpg", ".txt").replace(".png", ".txt")
            label_root = root.replace(images_path, labels_path)
            label_path = os.path.join(label_root, label_file)

            if os.path.exists(label_path):
                # 读取标签
                with open(label_path, "r") as f:
                    lines = f.readlines()

                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = parts[0]
                        x_center = float(parts[1]) * new_width / original_width
                        y_center = float(parts[2]) * new_height / original_height
                        bbox_width = float(parts[3]) * new_width / original_width
                        bbox_height = float(parts[4]) * new_height / original_height
                        new_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")

                # 保存新的标签文件
                output_label_dir = os.path.join(output_labels_path, relative_path)
                os.makedirs(output_label_dir, exist_ok=True)

                output_label_path = os.path.join(output_label_dir, label_file)
                with open(output_label_path, "w") as f:
                    f.writelines(new_lines)
            else:
                print(f"警告: 标签文件 {label_path} 不存在，跳过处理。")

print("分辨率调整完成！")
