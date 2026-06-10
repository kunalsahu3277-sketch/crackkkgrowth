import os
import re
import cv2
import csv
import sys
import numpy as np
import pandas as pd

from ultralytics import YOLO
from skimage.morphology import skeletonize

# -------------------------------
# PATHS
# -------------------------------

MODEL_PATH = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\runs\segment\runs_seg\crack_segmentation-4\weights\best.pt"

IMAGE_DIR = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\images\test"

OUTPUT_DIR = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\tracking_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUTPUT_DIR, "tracking.csv")
VIDEO_PATH = os.path.join(OUTPUT_DIR, "tracked_video.mp4")

# -------------------------------
# BYTETRACK IMPORT
# -------------------------------

sys.path.append(
    r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\ByteTrack"
)

from yolox.tracker.byte_tracker import BYTETracker

# -------------------------------
# BYTETRACK CONFIG
# -------------------------------

class Args:
    track_thresh = 0.15
    track_buffer = 60
    match_thresh = 0.85
    mot20 = False

# -------------------------------
# LOAD MODEL
# -------------------------------

model = YOLO(r"runs\segment\runs_seg\crack_segmentation-4\weights\best.pt")

# -------------------------------
# IMAGE SORTING
# -------------------------------

all_images = sorted(
    [f for f in os.listdir("images/test") if f.endswith(".png")]
)

def get_sequence_name(filename):
    m = re.match(r"(seq\d+)_frame\d+", filename)
    if m:
        return m.group(1)
    return "unknown"

# -------------------------------
# VIDEO WRITER
# -------------------------------

video_writer = cv2.VideoWriter(
    VIDEO_PATH,
    cv2.VideoWriter_fourcc(*'mp4v'),
    10,
    (512, 512)
)

# -------------------------------
# CSV HEADER
# -------------------------------

csv_rows = []

current_sequence = None
tracker = None

# -------------------------------
# LOOP
# -------------------------------

for frame_idx, image_name in enumerate(all_images):

    seq_name = get_sequence_name(image_name)

    # RESET TRACKER WHEN SEQUENCE CHANGES
    if seq_name != current_sequence:

        current_sequence = seq_name

        tracker = BYTETracker(
            Args(),
            frame_rate=30
        )

        print(f"\nNew Sequence: {seq_name}")

    image_path = os.path.join(
        "images/test",
        image_name
    )

    image = cv2.imread(image_path)

    result = model.predict(
        image,
        verbose=False
    )[0]

    detections = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        for box, score in zip(boxes, scores):

            x1, y1, x2, y2 = box

            detections.append(
                [x1, y1, x2, y2, score]
            )

    detections = np.array(
        detections,
        dtype=float
    )

    if len(detections) == 0:

        video_writer.write(image)
        continue

    online_targets = tracker.update(
        detections,
        [512, 512],
        [512, 512]
    )

    masks = None

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()

    # --------------------------------
    # PROCESS TRACKS
    # --------------------------------

    for i, track in enumerate(online_targets):

        track_id = int(track.track_id)

        x, y, w, h = track.tlwh

        x1 = int(x)
        y1 = int(y)
        x2 = int(x + w)
        y2 = int(y + h)

        confidence = 0.0

        if len(result.boxes) > i:
            confidence = float(
                result.boxes.conf[i]
            )

        length_pixels = 0
        width_pixels = 0
        area_pixels = 0
        centroid_x = 0
        centroid_y = 0

        if masks is not None and i < len(masks):

            mask = masks[i]

            binary_mask = (
                mask > 0.5
            ).astype(np.uint8)

            area_pixels = int(
                np.sum(binary_mask)
            )

            skeleton = skeletonize(
                binary_mask.astype(bool)
            )

            length_pixels = int(
                np.sum(skeleton)
            )

            if length_pixels > 0:
                width_pixels = (
                    area_pixels /
                    length_pixels
                )

            ys, xs = np.where(
                binary_mask > 0
            )

            if len(xs) > 0:

                centroid_x = float(
                    np.mean(xs)
                )

                centroid_y = float(
                    np.mean(ys)
                )

                overlay = image.copy()

                mask_resized = cv2.resize(mask, (overlay.shape[1], overlay.shape[0]))
                overlay[:, :, 1] = (mask_resized * 255).astype(np.uint8)

                image = cv2.addWeighted(
                    image,
                    1.0,
                    overlay,
                    0.3,
                    0
                )

        csv_rows.append([
            seq_name,
            image_name,
            track_id,
            confidence,
            length_pixels,
            width_pixels,
            area_pixels,
            centroid_x,
            centroid_y,
            x1,
            y1,
            x2,
            y2
        ])

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = (
            f"ID:{track_id} "
            f"L:{length_pixels} "
            f"W:{width_pixels:.2f}"
        )

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    video_writer.write(image)

# -------------------------------
# SAVE CSV
# -------------------------------

df = pd.DataFrame(
    csv_rows,
    columns=[
        "sequence",
        "frame",
        "track_id",
        "confidence",
        "length_pixels",
        "width_pixels",
        "area_pixels",
        "centroid_x",
        "centroid_y",
        "x1",
        "y1",
        "x2",
        "y2"
    ]
)

df.to_csv(
    CSV_PATH,
    index=False
)

video_writer.release()

print("\nDONE")
print("CSV :", CSV_PATH)
print("VIDEO :", VIDEO_PATH)