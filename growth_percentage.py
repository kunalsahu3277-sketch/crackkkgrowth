from ultralytics import YOLO
from tracker.byte_track import BYTETracker
import cv2
import numpy as np
import os
import csv

# =========================
# PATHS
# =========================

MODEL_PATH = "runs/detect/runs/crack_detection-5/weights/best.pt"
IMAGE_FOLDER = "images/test"
OUTPUT_VIDEO = "tracked_output3.avi"
OUTPUT_CSV = "crack_growth.csv"

# =========================
# BYTE TRACK PARAMETERS
# =========================

class Args:
    track_thresh = 0.1
    track_buffer = 30
    match_thresh = 0.9
    mot20 = False

# =========================
# LOAD MODEL
# =========================

model = YOLO("runs/detect/runs/crack_detection-5/weights/best.pt")

tracker = BYTETracker(
    Args(),
    frame_rate=30
)

# =========================
# IMAGE LIST
# =========================

image_files = sorted([
    f for f in os.listdir("images/test")
    if f.lower().endswith(
        (".jpg", ".jpeg", ".png")
    )
])

if len(image_files) == 0:
    raise ValueError(
        "No images found!"
    )

# =========================
# FIRST FRAME
# =========================

first_frame = cv2.imread(
    os.path.join(
        "images/test",
        image_files[0]
    )
)

if first_frame is None:
    raise ValueError(
        "Cannot read first image!"
    )

h, w = first_frame.shape[:2]

# =========================
# VIDEO WRITER
# =========================

video = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"XVID"),
    10,
    (w, h)
)

# =========================
# CSV FILE
# =========================

csv_file = open(
    OUTPUT_CSV,
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "Frame",
    "Track_ID",
    "Length_px",
    "Growth_percent"
])

# =========================
# STORE INITIAL LENGTHS
# =========================

initial_lengths = {}

frame_number = 0

# =========================
# PROCESS IMAGES
# =========================

# =========================
# PROCESS IMAGES (COMPLETE LOOP)
# =========================

for image_name in image_files:
    frame_number += 1
    frame_path = os.path.join("images/test", image_name)
    frame = cv2.imread(frame_path)

    if frame is None:
        print(f"Skipped: {frame_path}")
        continue

    # 1. Image ko model ke dimensions me resize karo
    frame = cv2.resize(frame, (w, h))

    # 2. YOLO se prediction lo
    results = model(frame)[0]
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        detections.append([x1, y1, x2, y2, conf])

    # 3. Tracker format check
    if len(detections) > 0:
        detections = np.array(detections, dtype=float)
    else:
        detections = np.empty((0, 5), dtype=float)

    # 4. Tracker update
    online_targets = tracker.update(
        detections,
        [h, w],
        (h, w)
    )

    print(f"{image_name} Detections = {len(detections)} Tracks = {len(online_targets)}")

    # 5. Targets ke upar loop aur drawing
    for target in online_targets:
        x, y, bw, bh = target.tlwh
        track_id = target.track_id

        x1 = int(x)
        y1 = int(y)
        x2 = int(x + bw)
        y2 = int(y + bh)

        current_length = max(bw, bh)

        if track_id not in initial_lengths:
            initial_lengths[track_id] = current_length

        initial_length = initial_lengths[track_id]
        growth_percent = ((current_length - initial_length) / initial_length) * 100

        # Excel me data save karo
        writer.writerow([image_name, track_id, current_length, growth_percent])

        # Frame par rectangle aur text draw karo
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # === SABSE IMPORTANT VALI LINE ===
    # Har image par drawing hone ke baad, us badle hue 'frame' ko video me save karo
    # Dhyan dein: Ye 'for target' ke bahar hai, par 'for image_name' ke andar hai.
    video.write(frame)

# ==========================================
# === LOOP KHATAM HONE KE BAAD (SABSE END) ===
# ==========================================
# Poore loop se bahar aakar files ko final close/save karo
video.release()
csv_file.close()
cv2.destroyAllWindows()

print("video aur excel dono perfectly done!")