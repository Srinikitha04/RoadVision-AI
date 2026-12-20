
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from pathlib import Path
import csv
import time
from collections import Counter

# ==========================================
# ROADVISION AI
# Step 25 - YOLO Object Detection
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs/object_detection"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load KITTI image

images = sorted(IMAGE_DIR.glob("um_*.png"))

if not images:
    raise FileNotFoundError("KITTI images not found")

image_path = images[0]
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load image")

h, w = image.shape[:2]

# 2. Load pretrained YOLO model

model_path = MODEL_DIR / "yolov8n.pt"

print("Loading YOLO model...")

model = YOLO(str(model_path))

# 3. ADAS object classes

target_classes = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
    9: "Traffic Light",
    11: "Stop Sign"
}

colors = {
    0: (0, 0, 255),
    1: (255, 255, 0),
    2: (0, 255, 0),
    3: (255, 0, 255),
    5: (255, 0, 0),
    7: (0, 165, 255),
    9: (0, 255, 255),
    11: (128, 0, 255)
}

# 4. Warm up model

model.predict(
    source=image,
    imgsz=640,
    device="cpu",
    verbose=False
)

# 5. Object detection

start = time.perf_counter()

results = model.predict(
    source=image,
    imgsz=640,
    conf=0.25,
    iou=0.45,
    classes=list(target_classes.keys()),
    device="cpu",
    verbose=False
)

elapsed = (time.perf_counter() - start) * 1000

result = image.copy()
object_mask = np.zeros_like(image)

detections = []
counts = Counter()

# 6. Extract bounding boxes

for box in results[0].boxes:

    class_id = int(box.cls.item())
    confidence = float(box.conf.item())

    x1, y1, x2, y2 = map(
        int, box.xyxy[0].cpu().tolist()
    )

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    if x2 <= x1 or y2 <= y1:
        continue

    label = target_classes[class_id]
    color = colors[class_id]

    counts[label] += 1

    # Draw bounding box

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    text = f"{label} {confidence:.2f}"

    (tw, th), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        1
    )

    text_y = max(y1, th + 8)

    cv2.rectangle(
        result,
        (x1, text_y - th - 8),
        (min(x1 + tw + 6, w - 1), text_y),
        color,
        -1
    )

    cv2.putText(
        result,
        text,
        (x1 + 3, text_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    # Bounding-box visualization

    cv2.rectangle(
        object_mask,
        (x1, y1),
        (x2, y2),
        color,
        -1
    )

    detections.append({
        "Image": image_path.name,
        "Object ID": len(detections) + 1,
        "Class": label,
        "Confidence": round(confidence, 4),
        "X1": x1,
        "Y1": y1,
        "X2": x2,
        "Y2": y2,
        "Width": x2 - x1,
        "Height": y2 - y1
    })

# 7. Detection summary

cv2.putText(
    result,
    f"RoadVision AI | Objects: {len(detections)}",
    (15, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 255, 0),
    2
)

# 8. Save detection outputs

outputs = {
    "original_road.png": image,
    "yolo_object_detection.png": result,
    "object_bounding_box_mask.png": object_mask
}

for name, output in outputs.items():

    if not cv2.imwrite(
        str(OUTPUT_DIR / name), output
    ):
        raise IOError(f"Unable to save {name}")

# 9. Save CSV report

csv_path = OUTPUT_DIR / "object_detections.csv"

columns = [
    "Image",
    "Object ID",
    "Class",
    "Confidence",
    "X1",
    "Y1",
    "X2",
    "Y2",
    "Width",
    "Height"
]

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=columns
    )

    writer.writeheader()
    writer.writerows(detections)

# 10. Performance report

fps = 1000 / elapsed if elapsed > 0 else 0

report = [
    "========== ROADVISION AI ==========",
    "Step 25 - YOLO Object Detection",
    f"Image: {image_path.name}",
    f"Resolution: {w} x {h}",
    "Model: YOLOv8 Nano",
    "Device: CPU",
    f"Total objects: {len(detections)}",
    f"Prediction time: {elapsed:.2f} ms",
    f"Estimated prediction FPS: {fps:.2f}",
    "",
    "========== OBJECT COUNTS =========="
]

for name, count in sorted(counts.items()):
    report.append(f"{name}: {count}")

if not detections:
    report.append("No target objects detected")

if detections:

    avg_conf = np.mean([
        d["Confidence"] for d in detections
    ])

    report.append(
        f"Average confidence: {avg_conf * 100:.2f}%"
    )

report.extend([
    "",
    "Confidence is not measured accuracy.",
    "Object ground-truth evaluation not performed.",
    "Outputs saved successfully."
])

summary = "\n".join(report)

print("\n" + summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

# 11. Visualization

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 8),
    constrained_layout=True
)

axes[0, 0].imshow(
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
)

axes[0, 0].set_title("Original Road")
axes[0, 0].axis("off")

axes[0, 1].imshow(
    cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
)

axes[0, 1].set_title("YOLO Object Detection")
axes[0, 1].axis("off")

axes[1, 0].imshow(
    cv2.cvtColor(object_mask, cv2.COLOR_BGR2RGB)
)

axes[1, 0].set_title("Object Bounding Box Regions")
axes[1, 0].axis("off")

if counts:

    names = list(counts.keys())
    values = list(counts.values())

    bars = axes[1, 1].bar(
        names,
        values,
        color="seagreen"
    )

    axes[1, 1].bar_label(bars)
    axes[1, 1].set_ylabel("Number of Objects")
    axes[1, 1].set_ylim(0, max(values) + 1)
    axes[1, 1].tick_params(axis="x", rotation=20)

else:

    axes[1, 1].text(
        0.5, 0.5,
        "No objects detected",
        ha="center",
        va="center"
    )

axes[1, 1].set_title("Detected Object Distribution")

fig.suptitle(
    "RoadVision AI - YOLO Object Detection",
    fontsize=18
)

fig.savefig(
    OUTPUT_DIR / "object_detection_dashboard.png",
    dpi=150
)

print("Output folder:", OUTPUT_DIR)

plt.show()
