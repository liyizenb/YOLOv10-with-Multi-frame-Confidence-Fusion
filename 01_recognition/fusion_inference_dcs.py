import os
import sys
import time
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd
import timm
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import warnings
warnings.filterwarnings('ignore')

# ===================== 参数设置 =====================
data_root = r"E:/yolo-pic/data_used/yolo10s_corn_labeled"
model_path = "corn_root_classifier.pth"
num_classes = 4
class_names = ["layer-0", "layer-1", "layer-2", "obscured"]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 128  # 增大批量
NUM_WORKERS = 8  # 图像加载线程数

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ===================== 模型加载 =====================
print(f"[{device}] Loading model...")
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ===================== 多线程图像加载 =====================
def load_image(path):
    return transform(Image.open(path).convert('RGB'))

def predict_batch(img_paths):
    # 多线程并行加载
    tensors = []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(load_image, p): p for p in img_paths}
        for future in as_completed(futures):
            tensors.append(future.result())
    
    batch_tensor = torch.stack(tensors).to(device)
    with torch.no_grad():
        outputs = model(batch_tensor)
        probs = F.softmax(outputs, dim=1).cpu().numpy()
    return probs

# ===================== 文件夹汇总函数 =====================
def analyze_folder(folder_path):
    files = sorted([f for f in os.listdir(folder_path)
             if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    if not files:
        return None

    img_paths = [os.path.join(folder_path, f) for f in files]
    # 直接对前三类置信度求和
    S = [0.0, 0.0, 0.0]
    total_count = 0
    class_counts = Counter()
    
    for i in range(0, len(img_paths), BATCH_SIZE):
        probs = predict_batch(img_paths[i:i + BATCH_SIZE])
        for p in probs:
            l0, l1, l2, o = p
            # 直接累加前三类置信度
            S[0] += l0
            S[1] += l1
            S[2] += l2
            total_count += 1
            class_counts[class_names[p.argmax()]] += 1

    max_idx = int(torch.tensor(S).argmax())
    return {
        "folder": os.path.basename(folder_path),
        "S0": S[0], "S1": S[1], "S2": S[2],
        "pred": class_names[max_idx],
        "img_count": total_count,
        "class_counts": class_counts
    }

# ===================== 主程序 =====================
folder_list = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
total_folders = len(folder_list)

print(f"Processing {total_folders} folders (workers={NUM_WORKERS}, batch={BATCH_SIZE})...\n")

start_time = time.time()
results = []
all_class_counts = Counter()
total_images = 0

for i, subdir in enumerate(folder_list):
    res = analyze_folder(os.path.join(data_root, subdir))
    if res:
        results.append(res)
        all_class_counts.update(res['class_counts'])
        total_images += res['img_count']
    
    bar_len = 20
    filled = int(bar_len * (i + 1) / total_folders)
    bar = '█' * filled + '░' * (bar_len - filled)
    pct = (i + 1) / total_folders * 100
    sys.stdout.write(f"\r[{bar}] {pct:5.1f}% ({i+1}/{total_folders})  |  elapsed: {time.time()-start_time:.1f}s")
    sys.stdout.flush()

elapsed = time.time() - start_time
print(f"\n\n总耗时: {elapsed:.1f}s | 速度: {total_images/elapsed:.1f} imgs/s")

# ===================== 保存结果 =====================
if results:
    save_results = [{k: v for k, v in r.items() if k != 'class_counts'} for r in results]
    df = pd.DataFrame(save_results)
    # 按第一列（folder）的数字大小升序排列
    df['sort_key'] = df['folder'].str.extract(r'(\d+)').astype(int)
    df = df.sort_values('sort_key').drop('sort_key', axis=1).reset_index(drop=True)
    save_path = os.path.join(os.getcwd(), "dcs_predictions.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    
    print("=" * 50)
    print(f"总文件夹: {len(results)} | 总图片: {total_images}")
    print("-" * 50)
    
    print("图片类别分布:")
    for cls in class_names:
        count = all_class_counts.get(cls, 0)
        pct = count / total_images * 100 if total_images > 0 else 0
        print(f"  {cls}: {count} ({pct:.1f}%)")
    
    pred_dist = Counter([r['pred'] for r in results])
    print("\n文件夹预测分布:")
    for cls in class_names:
        count = pred_dist.get(cls, 0)
        pct = count / len(results) * 100 if results else 0
        print(f"  {cls}: {count} ({pct:.1f}%)")
    
    avg_S0 = sum(r['S0'] for r in results) / len(results)
    avg_S1 = sum(r['S1'] for r in results) / len(results)
    avg_S2 = sum(r['S2'] for r in results) / len(results)
    print(f"\n平均S值: S0={avg_S0:.2f} S1={avg_S1:.2f} S2={avg_S2:.2f}")
    print(f"\n结果已保存: {save_path}")
    print("=" * 50)
else:
    print("⚠️ 未找到任何有效的图片文件夹。")
