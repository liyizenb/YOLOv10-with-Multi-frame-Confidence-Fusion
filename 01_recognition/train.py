import torch

# 修复PyTorch 2.6+的权重加载安全问题 - monkeypatch torch.load
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLOv10

if __name__ == '__main__':
    model = YOLOv10('D:/Coding/python/yolov10-main/yolov10-main/yolomodels/yolov10n.pt')
    model.train(
        data='D:/Coding/python/yolov10-main/yolov10-main/ultralytics/cfg/datasets/VOC.yaml',
        epochs=50,
        batch=8,
        workers=2,
        imgsz=640,
        mosaic=False,
        device=[0,]
    )
