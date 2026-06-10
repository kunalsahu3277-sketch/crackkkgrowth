from ultralytics import YOLO
import cv2
import os
import pandas as pd
import numpy as np

# =====================================================
# PATHS
# =====================================================

MODEL_PATH = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\runs\detect\runs\crack_detection-5\weights\best.pt"

IMAGE_FOLDER = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\images\test"

OUTPUT_DIR = "output"

TRACKED_IMAGES_DIR = os.path.join(OUTPUT_DIR, "tracked_images")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TRACKED_IMAGES_DIR, exist_ok=True)

# =====================================================
# LOAD MODEL
# =====================================================

model = YOLO(MODEL_PATH)

# =====================================================
# IMAGE LIST
# =====================================================

image_files = sorted(
    [
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
)

print(f"Total images found: {len(image_files)}")

# =====================================================
# STORAGE
# =====================================================

tracking_data = []

video_writer = None

# =====================================================
# PROCESS
# =====================================================

for frame_idx, image_name in enumerate(image_files):

    image_path = os.path.join(IMAGE_FOLDER, image_name)

    frame = cv2.imread(image_path)

    if frame is None:
        continue

    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        verbose=False
    )

    annotated_frame = frame.copy()

    boxes = results[0].boxes

    if boxes.id is not None:

        ids = boxes.id.cpu().numpy().astype(int)

        xyxy = boxes.xyxy.cpu().numpy()

        confs = boxes.conf.cpu().numpy()

        for track_id, box, conf in zip(ids, xyxy, confs):

            x1, y1, x2, y2 = box

            bbox_width = x2 - x1
            bbox_height = y2 - y1

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # ==================================
            # APPROX CRACK LENGTH & WIDTH
            # ==================================

            crack_length = max(bbox_width, bbox_height)

            crack_width = min(bbox_width, bbox_height)

            # ==================================
            # DRAW
            # ==================================

            cv2.rectangle(
                annotated_frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            text = (
                f"ID:{track_id} "
                f"L:{crack_length:.1f}px "
                f"W:{crack_width:.1f}px"
            )

            cv2.putText(
                annotated_frame,
                text,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # ==================================
            # SAVE DATA
            # ==================================

            tracking_data.append([
                frame_idx,
                image_name,
                track_id,
                center_x,
                center_y,
                bbox_width,
                bbox_height,
                crack_length,
                crack_width,
                float(conf)
            ])

    # ==================================
    # VIDEO WRITER
    # ==================================

    if video_writer is None:

        h, w = annotated_frame.shape[:2]

        video_writer = cv2.VideoWriter(
            os.path.join(OUTPUT_DIR, "tracked_video.mp4"),
            cv2.VideoWriter_fourcc(*'mp4v'),
            30,
            (w, h)
        )

    video_writer.write(annotated_frame)

    # ==================================
    # SAVE IMAGE
    # ==================================

    save_path = os.path.join(
        TRACKED_IMAGES_DIR,
        image_name
    )

    cv2.imwrite(save_path, annotated_frame)

    print(f"Processed: {image_name}")

# =====================================================
# RELEASE VIDEO
# =====================================================

if video_writer:
    video_writer.release()

# =====================================================
# CSV
# =====================================================

df = pd.DataFrame(
    tracking_data,
    columns=[
        "frame",
        "image",
        "track_id",
        "center_x",
        "center_y",
        "bbox_width",
        "bbox_height",
        "crack_length",
        "crack_width",
        "confidence"
    ]
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "tracking_results.csv"
)

df.to_csv(csv_path, index=False)

# =====================================================
# STATISTICS
# =====================================================

stats = []

for track_id in df["track_id"].unique():

    sub = df[df["track_id"] == track_id]

    first_length = sub["crack_length"].iloc[0]
    last_length = sub["crack_length"].iloc[-1]

    growth = last_length - first_length

    growth_percent = (
        growth / first_length * 100
        if first_length > 0
        else 0
    )

    stats.append([
        track_id,
        len(sub),
        first_length,
        last_length,
        growth,
        growth_percent
    ])

stats_df = pd.DataFrame(
    stats,
    columns=[
        "track_id",
        "frames_seen",
        "initial_length",
        "final_length",
        "growth_pixels",
        "growth_percent"
    ]
)

stats_df.to_csv(
    os.path.join(OUTPUT_DIR, "statistics.csv"),
    index=False
)

print("\nDONE")
print("Tracked Images Saved")
print("Video Saved")
print("CSV Saved")
print("Statistics Saved")