import os
import glob
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Standard clean import
from byte_tracker import BYTETracker

# ==================== ENVIRONMENT CONFIGURATION ====================
IMAGE_DIR = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\images\test"
MODEL_PATH = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\runs\detect\runs\crack_detection-5\weights\best.pt"

# Naya dedicated output folder path
OUTPUT_BASE_DIR = r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\Tracking_Outputs"
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_BASE_DIR, "crack_tracking_output.mp4")
OUTPUT_EXCEL_PATH = os.path.join(OUTPUT_BASE_DIR, "crack_growth_report.xlsx")
# ===================================================================

def calculate_metrics(tlwh):
    _, _, w, h = tlwh
    length = np.sqrt(w**2 + h**2)
    area = w * h
    return round(length, 2), round(area, 2)

def main():
    # Automatically naya output folder create karne ke liye condition
    if not os.path.exists(OUTPUT_BASE_DIR):
        os.makedirs(OUTPUT_BASE_DIR)
        print(f"[INFO] Created new directory for analytical exports: {OUTPUT_BASE_DIR}")

    print("\n================================================================================")
    print("[INITIALIZING] Loading pre-trained YOLOv11 structural weights...")
    print("================================================================================")
    model = YOLO(MODEL_PATH)
    tracker = BYTETracker(track_thresh=0.25, match_thresh=0.8)

    img_extensions = ("*.png", "*.jpg", "*.jpeg")
    image_paths = []
    for ext in img_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))
    image_paths = sorted(image_paths)

    if not image_paths:
        raise FileNotFoundError(f"[ERROR] No sequential crack profile images found at target location: {IMAGE_DIR}")
    
    print(f"[SUCCESS] Verified sequential dataset stack. Total frame count: {len(image_paths)}")

    sample_img = cv2.imread(image_paths[0])
    h_img, w_img, _ = sample_img.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, 5.0, (w_img, h_img))

    track_history = {}
    excel_records = []

    print("\n[PROCESSING] Executing multi-object tracking and bounding box scaling...")
    for frame_idx, img_path in enumerate(image_paths, start=1):
        frame = cv2.imread(img_path)
        filename = os.path.basename(img_path)

        results = model(frame, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()

        online_targets = tracker.update(boxes, scores)

        for target in online_targets:
            tid = target.track_id
            tlwh = target.tlwh
            tlbr = target.tlbr
            
            curr_length, curr_area = calculate_metrics(tlwh)

            if tid not in track_history:
                track_history[tid] = {}
            track_history[tid][frame_idx] = curr_length

            initial_frame_idx = min(track_history[tid].keys())
            baseline_length = track_history[tid][initial_frame_idx]
            
            growth_pct = 0.0 if baseline_length == 0 else ((curr_length - baseline_length) / baseline_length) * 100.0

            excel_records.append({
                "Frame_Index": frame_idx,
                "Image_Name": filename,
                "Crack_ID": f"Crack_{tid}",
                "Box_Width_px": round(tlwh[2], 1),
                "Box_Height_px": round(tlwh[3], 1),
                "Calculated_Length_px": curr_length,
                "Growth_Percentage": round(growth_pct, 2)
            })

            x1, y1, x2, y2 = map(int, tlbr)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {tid} | L: {curr_length}px", (x1, max(y1 - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f"Growth: {growth_pct:.1f}%", (x1, min(y2 + 20, h_img - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)

        video_writer.write(frame)

    video_writer.release()
    print("\n================================================================================")
    print(f"[EXPORT SUCCESS] Tracking compilation video securely saved at:\n➡️ {OUTPUT_VIDEO_PATH}")

    df = pd.DataFrame(excel_records)
    if not df.empty:
        df.to_excel(OUTPUT_EXCEL_PATH, index=False, sheet_name="Crack Analysis")
        print(f"[EXPORT SUCCESS] Quantitative crack structural telemetry spreadsheet generated at:\n➡️ {OUTPUT_EXCEL_PATH}")
    else:
        print("[METRIC WARNING] Data compilation aborted: No viable tracking vectors were recorded by the system.")
    print("================================================================================")

if __name__ == "__main__":
    main()