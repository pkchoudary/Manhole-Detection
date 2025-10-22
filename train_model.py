import os
import torch
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks

# ✅ Allow YOLO's DetectionModel class to load safely
torch.serialization.add_safe_globals([tasks.DetectionModel])

# ✅ Absolute path to your dataset YAML
dataset_yaml = r"C:\Users\vippa\yolo_env\dataset\data.yaml"

# ✅ Check if the YAML exists
if not os.path.exists(dataset_yaml):
    raise FileNotFoundError(f"Dataset config file not found: {dataset_yaml}")

# ✅ Load pretrained YOLOv8 model
model = YOLO('yolov8n.pt')

# ✅ Train the model
model.train(
    data=dataset_yaml,       # dataset config file
    epochs=50,               # number of epochs
    imgsz=640,               # image size
    batch=16,                # batch size
    project='drainage_detection',  # save directory
    name='yolov8n_custom3'          # experiment name
)
