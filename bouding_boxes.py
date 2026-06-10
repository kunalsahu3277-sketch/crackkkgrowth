import cv2
import os

# Dataset folders
image_folder = "images/train"
label_folder = "labels/train"

# Output folder
output_folder = "boxed_images"
os.makedirs(output_folder, exist_ok=True)

# Supported image extensions
extensions = (".jpg", ".jpeg", ".png")

count = 0

for image_name in os.listdir(image_folder):

    if not image_name.lower().endswith(extensions):
        continue

    image_path = os.path.join(image_folder, image_name)

    # Corresponding label file
    label_name = os.path.splitext(image_name)[0] + ".txt"
    label_path = os.path.join(label_folder, label_name)

    # Check image exists
    image = cv2.imread(image_path)

    if image is None:
        print(f"Cannot read image: {image_name}")
        continue

    h, w = image.shape[:2]

    # Check label file exists
    if not os.path.exists(label_path):
        print(f"Label not found: {label_name}")
        continue

    # Read labels
    with open(label_path, "r") as f:
        lines = f.readlines()

    print(f"\nProcessing: {image_name}")
    print(f"Labels found: {len(lines)}")

    for line in lines:

        parts = line.strip().split()

        # YOLO format must contain 5 values
        if len(parts) != 5:
            print("Invalid label line:", line)
            continue

        try:
            class_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            box_width = float(parts[3])
            box_height = float(parts[4])

            # YOLO -> Pixel conversion
            x_center *= w
            y_center *= h
            box_width *= w
            box_height *= h

            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)

            # Draw rectangle
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Class ID text
            cv2.putText(
                image,
                str(class_id),
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        except Exception as e:
            print("Label error:", e)

    save_path = os.path.join(output_folder, image_name)
    cv2.imwrite(save_path, image)

    count += 1
    print(f"Saved: {save_path}")

print(f"\nDone! {count} images saved in '{output_folder}'")