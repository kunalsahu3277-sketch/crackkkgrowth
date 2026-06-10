import os
import cv2
import numpy as np

# ======================================
# ROOT PATH
# ======================================

ROOT = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK"

MASK_DIRS = [
    "train",
    "val",
    "test"
]

# ======================================
# PROCESS EACH SPLIT
# ======================================

for split in MASK_DIRS:

    mask_folder = os.path.join(ROOT, "masks", split)

    output_folder = os.path.join(ROOT, "seg_labels", split)

    os.makedirs(output_folder, exist_ok=True)

    mask_files = [
        f for f in os.listdir(mask_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(f"\nProcessing {split} ...")

    for mask_name in mask_files:

        mask_path = os.path.join(mask_folder, mask_name)

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            continue

        h, w = mask.shape

        # binary
        _, binary = cv2.threshold(
            mask,
            127,
            255,
            cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        label_lines = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < 10:
                continue

            contour = contour.squeeze()

            if len(contour.shape) != 2:
                continue

            points = []

            for x, y in contour:

                xn = x / w
                yn = y / h

                points.append(f"{xn:.6f}")
                points.append(f"{yn:.6f}")

            if len(points) < 6:
                continue

            line = "0 " + " ".join(points)

            label_lines.append(line)

        txt_name = os.path.splitext(mask_name)[0] + ".txt"

        txt_path = os.path.join(
            output_folder,
            txt_name
        )

        with open(txt_path, "w") as f:

            for line in label_lines:
                f.write(line + "\n")

    print(f"Done: {split}")

print("\nAll masks converted.")