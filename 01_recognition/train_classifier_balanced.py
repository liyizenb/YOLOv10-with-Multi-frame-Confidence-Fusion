import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from collections import Counter

# ========================
# 参数设置
# ========================
data_dir = "E:/yolo-pic/new_select"  # 你的数据集路径
batch_size = 8
epochs = 20
device = torch.device("cpu")

# ========================
# 数据预处理
# ========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 统一图片尺寸
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 使用 ImageFolder 自动读取文件夹标签
dataset = datasets.ImageFolder(root=data_dir, transform=transform)
num_classes = len(dataset.classes)  # 自动获取实际类别数
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
print(f"检测到的类别: {dataset.classes}")

# ========================
# 计算类别权重（处理类别不平衡）
# ========================
class_counts = Counter(dataset.targets)
total_samples = len(dataset.targets)
# 计算类别权重：权重 = 样本总数 / (类别数 × 该类样本数)
class_weights = torch.tensor([total_samples / (num_classes * count) for count in class_counts.values()], dtype=torch.float32)
class_weights = class_weights / class_weights.sum() * num_classes  # 归一化
print(f"类别样本数: {class_counts}")
print(f"类别权重: {class_weights}")

# ========================
# 模型定义
# ========================
# 使用 EfficientNet-B3（预训练，支持 timm）
model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes)
model.to(device)

# ========================
# 损失函数与优化器
# ========================
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ========================
# 训练循环
# ========================
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}]  Loss: {running_loss/len(loader):.4f}")

# ========================
# 保存模型
# ========================
torch.save(model.state_dict(), "corn_root_classifier_balanced.pth")
print("模型已保存为 corn_root_classifier_balanced.pth")