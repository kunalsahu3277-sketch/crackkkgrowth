from ultralytics import YOLO

# Load pretrained segmentation model
model = YOLO("yolo11s-seg.pt")

results = model.train(
    data="dataset_seg.yaml",
    epochs=20,
    imgsz=520,
    batch=4,
    workers=0,
    patience=20,
    project="runs_seg",
    name="crack_segmentation"
)