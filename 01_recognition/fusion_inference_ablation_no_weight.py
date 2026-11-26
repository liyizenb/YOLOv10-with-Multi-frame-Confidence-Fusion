import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd
import timm

# ===================== 参数设置 =====================
data_root = r"cornn"  # 母文件夹路径
model_path = "corn_root_classifier.pth"
num_classes = 4
class_names = ["layer-0", "layer-1", "layer-2", "obscured"]

# ===================== 图像预处理 =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ===================== 模型加载 =====================
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# ===================== 图像预测函数 =====================
def predict_image(img_path):
    """对单张图像进行预测，返回四个类别的置信度"""
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        probs = F.softmax(output, dim=1)[0].numpy()
    return probs  # [l0, l1, l2, obscured]

# ===================== 文件夹汇总函数 (消融实验版) =====================
def analyze_folder(folder_path):
    """
    消融实验版本：
    去除 (1-o) 加权修正，直接对 layer-0, 1, 2 进行累加汇总
    """
    files = [f for f in os.listdir(folder_path)
             if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not files:
        return None  # 跳过空文件夹

    L = [0.0, 0.0, 0.0]  # 用于存储汇总的 L0, L1, L2
    
    for f in files:
        probs = predict_image(os.path.join(folder_path, f))
        l0, l1, l2, o = probs
        
        # --- 修改处：消融实验核心逻辑 ---
        # 移除原先的 L[0] += (1 - o) * l0 等加权逻辑
        # 直接进行置信度累加
        L[0] += l0
        L[1] += l1
        L[2] += l2

    # 在前三类中取最大值对应的类别索引
    max_idx = int(torch.tensor(L).argmax())
    pred_class = class_names[max_idx]

    return {
        "folder": os.path.basename(folder_path),
        "L0": L[0],
        "L1": L[1],
        "L2": L[2],
        "pred": pred_class
    }

# ===================== 主程序 =====================
results = []

# 遍历母文件夹下的所有子文件夹
for subdir in os.listdir(data_root):
    folder_path = os.path.join(data_root, subdir)
    if os.path.isdir(folder_path):
        res = analyze_folder(folder_path)
        if res is not None:
            results.append(res)
            print(f"🔬 [消融实验] {res['folder']} -> {res['pred']}")

# ===================== 保存结果 =====================
if results:
    df = pd.DataFrame(results)
    # 按植株编号（folder 列）的数字升序排列后保存
    df['sort_key'] = df['folder'].str.extract(r'(\d+)').astype(int)
    df = df.sort_values('sort_key').drop('sort_key', axis=1).reset_index(drop=True)
    # --- 修改处：使用差异化命名 ---
    save_path = os.path.join(os.getcwd(), "dcs_predictions.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ 消融实验数据已保存至: {save_path}")
else:
    print("⚠️ 未找到任何有效的图片文件夹。")