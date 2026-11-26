import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

# ========================
# 参数设置
# ========================
data_dir = "E:/yolo-pic/new_select_balanced"  # 你的数据集路径
num_classes = 4  # 四个类别：layer-0, layer-1, layer-2, obscured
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
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ========================
# 模型定义
# ========================
# 使用 EfficientNet-B3（预训练，支持 timm）
model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes)
model.to(device)

# ========================
# 损失函数与优化器
# ========================
criterion = nn.CrossEntropyLoss()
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
torch.save(model.state_dict(), "corn_root_classifier_balanced_kuochong.pth")
print("✅ 模型已保存为 corn_root_classifier.pth")
