import os
import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
from skimage.morphology import skeletonize

# =====================================================
# PATHS
# =====================================================

MODEL_PATH = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\runs\segment\runs_seg\crack_segmentation-4\weights\best.pt"

IMAGE_FOLDER = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\images\test"

OUTPUT_DIR = "crack_analysis_output"

# =====================================================
# CREATE OUTPUT FOLDERS
# =====================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

FRAME_DIR = os.path.join(OUTPUT_DIR, "frames")
os.makedirs(FRAME_DIR, exist_ok=True)

CSV_PATH = os.path.join(
    OUTPUT_DIR,
    "crack_measurements.csv"
)

VIDEO_PATH = os.path.join(
    OUTPUT_DIR,
    "crack_analysis.mp4"
)

# =====================================================
# LOAD MODEL
# =====================================================

model = YOLO(MODEL_PATH)

# =====================================================
# GET IMAGES
# =====================================================

image_files = sorted([
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if len(image_files) == 0:
    raise ValueError("No images found")

# =====================================================
# VIDEO SETTINGS
# =====================================================

first_img = cv2.imread(
    os.path.join(
        IMAGE_FOLDER,
        image_files[0]
    )
)

h, w = first_img.shape[:2]

video_writer = cv2.VideoWriter(
    VIDEO_PATH,
    cv2.VideoWriter_fourcc(*'mp4v'),
    10,
    (w, h)
)

# =====================================================
# RESULTS STORAGE
# =====================================================

all_results = []

# =====================================================
# PROCESS EACH FRAME
# =====================================================

for frame_idx, image_name in enumerate(image_files):

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    image = cv2.imread(image_path)

    results = model.predict(
        image,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    total_length = 0
    total_area = 0
    avg_width = 0

    if result.masks is not None:

        masks = result.masks.data.cpu().numpy()

        widths = []

        for mask in masks:

            mask = (mask > 0.5).astype(np.uint8)

            area = np.sum(mask)

            skeleton = skeletonize(
                mask.astype(bool)
            )

            length = np.sum(skeleton)

            width = (
                area / length
                if length > 0
                else 0
            )

            total_length += length
            total_area += area

            widths.append(width)

            # contour draw
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                image,
                contours,
                -1,
                (0,255,0),
                2
            )

        if len(widths):
            avg_width = np.mean(widths)

    # =================================================
    # TEXT
    # =================================================

    cv2.putText(
        image,
        f"Frame: {frame_idx}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        image,
        f"Length: {total_length:.1f}px",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        image,
        f"Width: {avg_width:.2f}px",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    cv2.putText(
        image,
        f"Area: {total_area:.1f}px",
        (20,160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,0),
        2
    )

    # =================================================
    # SAVE FRAME
    # =================================================

    save_frame = os.path.join(
        FRAME_DIR,
        image_name
    )

    cv2.imwrite(
        save_frame,
        image
    )

    video_writer.write(image)

    all_results.append([
        frame_idx,
        image_name,
        float(total_length),
        float(avg_width),
        float(total_area)
    ])

    print(
        f"{image_name} | "
        f"Length={total_length:.1f} | "
        f"Width={avg_width:.2f}"
    )

# =====================================================
# SAVE CSV
# =====================================================

df = pd.DataFrame(
    all_results,
    columns=[
        "frame",
        "image",
        "length_pixels",
        "width_pixels",
        "area_pixels"
    ]
)

df.to_csv(
    CSV_PATH,
    index=False
)

video_writer.release()

print("\nDone")
print("CSV:", CSV_PATH)
print("Video:", VIDEO_PATH)