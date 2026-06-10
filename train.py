from ultralytics import YOLO

# Pretrained model load karo
model = YOLO("yolo11n.pt")

# Training
results = model.train(
    data="dataset.yaml",
    epochs=60,
    imgsz=640,
    batch=8,
    workers=0,
    patience=15,
    project="runs",
    name="crack_detection"
)