from ultralytics import YOLO

model = YOLO(
    r"runs\segment\runs_seg\crack_segmentation-4\weights\best.pt"
)

results = model.predict(
    source=r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\images\test",
    save=True,
    conf=0.25
)