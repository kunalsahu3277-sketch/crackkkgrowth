from ultralytics import YOLO
from tracker.byte_track import BYTETracker
import cv2
import numpy as np
import os

# --------------------
# PATHS
# --------------------
MODEL_PATH = "runs/detect/runs/crack_detection-5/weights/best.pt"
IMAGE_FOLDER = "images\test"
OUTPUT_VIDEO = "tracked_output1.mp4"

# --------------------
# BYTE TRACK PARAMS
# --------------------
class Args:
    track_thresh = 0.5
    track_buffer = 30
    match_thresh = 0.8
    mot20 = False

# --------------------
# LOAD MODEL
# --------------------
model = YOLO("runs/detect/runs/crack_detection-5/weights/best.pt")

tracker = BYTETracker(
    Args(),
    frame_rate=30
)

# --------------------
# IMAGE LIST
# --------------------
image_files = sorted([
    f for f in os.listdir("images/test")
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if len(image_files) == 0:
    raise ValueError("No images found")

# --------------------
# FIRST FRAME
# --------------------
first_frame = cv2.imread(
    os.path.join(
        "images/test",
        image_files[0]
    )
)

if first_frame is None:
    raise ValueError("First image cannot be read")

h, w = first_frame.shape[:2]

# --------------------
# VIDEO WRITER
# --------------------
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    10,
    (w, h)
)

# --------------------
# PROCESS IMAGES
# --------------------
for image_name in image_files:

    frame_path = os.path.join(
        "images/test",
        image_name
    )

    frame = cv2.imread(frame_path)

    if frame is None:
        print("Skipped:", frame_path)
        continue

    frame = cv2.resize(frame, (w, h))

    results = model(frame)[0]

    detections = []

    for box in results.boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0]
            .cpu()
            .numpy()
        )

        conf = float(box.conf[0])

        detections.append(
            [x1, y1, x2, y2, conf]
        )

    if len(detections) > 0:

        detections = np.array(
            detections,
            dtype=float
        )

    else:

        detections = np.empty(
            (0, 5),
            dtype= float
        )

    online_targets = tracker.update(
        detections,
        [h, w],
        (h, w)
    )

    for target in online_targets:

        x, y, bw, bh = target.tlwh

        track_id = target.track_id

        x1 = int(x)
        y1 = int(y)
        x2 = int(x + bw)
        y2 = int(y + bh)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    video.write(frame)

# --------------------
# SAVE VIDEO
# --------------------
video.release()
cv2.destroyAllWindows()

print("Tracking Finished")
print("Saved:", OUTPUT_VIDEO)