import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm

# 参数
num_classes = 4
model_path = "corn_root_classifier.pth"

# 类别名称，与你的文件夹顺序一致
class_names = ["layer-0", "layer-1", "layer-2", "obscured"]

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 加载模型
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# 预测函数
def predict(img_path):
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        probs = F.softmax(output, dim=1)[0]
        for i, cls in enumerate(class_names):
            print(f"{cls}: {probs[i]*100:.2f}%")
        pred_class = class_names[probs.argmax()]
        print(f"\n✅ 预测结果: {pred_class}")

# 示例：预测一张图片
predict(r"D:\E\yolo-pic\cornn\191\2250.jpg")
