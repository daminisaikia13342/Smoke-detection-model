import torch

model = torch.hub.load(
    'ultralytics/yolov5',
    'yolov5s',
    pretrained=True
)

print("YOLOv5 model loaded successfully")
