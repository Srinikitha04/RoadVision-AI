import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
from collections import Counter
import time

# ==========================================
# ROADVISION AI
# Step 26 - Object Detection Analysis
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs/object_detection_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset

images = sorted(IMAGE_DIR.glob("*.png"))

if not images:
    raise FileNotFoundError("KITTI images not found")

# 2. Load existing YOLO model

model_path = MODEL_DIR / "yolov8n.pt"

if not model_path.exists():
    model_path = ROOT / "yolov8n.pt"

if not model_path.exists():
    model_path = "yolov8n.pt"

print("Loading YOLOv8 Nano model...")

model = YOLO(str(model_path))

# COCO road-related classes
# Person, Bicycle, Car, Motorcycle,
# Bus, Train, Truck, Traffic Light, Stop Sign

class_ids = [0, 1, 2, 3, 5, 6, 7, 9, 11]

object_rows = []
image_rows = []

object_counts = Counter()
processing_times = []
confidence_values = []

skipped = 0

# 3. Batch object detection

print("Total images:", len(images))

for index, image_path in enumerate(images, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        skipped += 1
        continue

    start = time.perf_counter()

    result = model.predict(
        source=image,
        device="cpu",
        imgsz=640,
        conf=0.25,
        classes=class_ids,
        verbose=False
    )[0]

    elapsed = (time.perf_counter() - start) * 1000

    processing_times.append(elapsed)

    image_counts = Counter()
    image_confidences = []

    # 4. Extract object information

    for box in result.boxes:

        class_id = int(box.cls.item())

        class_name = model.names[class_id]

        confidence = float(box.conf.item()) * 100

        x1, y1, x2, y2 = (
            box.xyxy[0].cpu().numpy().tolist()
        )

        object_counts[class_name] += 1
        image_counts[class_name] += 1

        confidence_values.append(confidence)
        image_confidences.append(confidence)

        object_rows.append({
            "Image": image_path.name,
            "Object": class_name,
            "Confidence (%)": confidence,
            "X1": round(x1, 2),
            "Y1": round(y1, 2),
            "X2": round(x2, 2),
            "Y2": round(y2, 2)
        })

    image_rows.append({
        "Image": image_path.name,
        "Total Objects": sum(image_counts.values()),
        "Average Confidence (%)": (
            np.mean(image_confidences)
            if image_confidences else np.nan
        ),
        "Processing Time (ms)": elapsed
    })

    print(
        f"[{index}/{len(images)}] "
        f"{image_path.name} | "
        f"Objects: {sum(image_counts.values())}"
    )

# 5. Create reports

if not image_rows:
    raise RuntimeError("No readable images evaluated")

object_columns = [
    "Image", "Object", "Confidence (%)",
    "X1", "Y1", "X2", "Y2"
]

object_df = pd.DataFrame(
    object_rows,
    columns=object_columns
)

image_df = pd.DataFrame(image_rows)

object_df.to_csv(
    OUTPUT_DIR / "all_object_detections.csv",
    index=False
)

image_df.to_csv(
    OUTPUT_DIR / "image_wise_analysis.csv",
    index=False
)

class_df = pd.DataFrame(
    sorted(
        object_counts.items(),
        key=lambda item: item[1],
        reverse=True
    ),
    columns=["Object", "Count"]
)

class_df.to_csv(
    OUTPUT_DIR / "object_class_counts.csv",
    index=False
)

# 6. Performance metrics

total_objects = sum(object_counts.values())

average_confidence = (
    np.mean(confidence_values)
    if confidence_values else None
)

average_time = np.mean(processing_times)

estimated_fps = (
    1000 / average_time
    if average_time > 0 else 0
)

images_with_objects = int(
    (image_df["Total Objects"] > 0).sum()
)

confidence_text = (
    f"{average_confidence:.2f}%"
    if average_confidence is not None
    else "Not available"
)

# 7. Summary report

summary = [
    "========== ROADVISION AI ==========",
    "Step 26 - Object Detection Analysis",
    "",
    f"Total dataset images: {len(images)}",
    f"Evaluated images: {len(image_df)}",
    f"Skipped images: {skipped}",
    f"Total object detections: {total_objects}",
    f"Images with detections: {images_with_objects}",
    f"Average confidence: {confidence_text}",
    f"Average prediction time: {average_time:.2f} ms",
    f"Estimated prediction FPS: {estimated_fps:.2f}",
    "",
    "========== OBJECT COUNTS =========="
]

for name, count in object_counts.most_common():
    summary.append(f"{name}: {count}")

summary.extend([
    "",
    "Confidence is not measured accuracy.",
    "Counts represent detections across images.",
    "Unique object tracking was not performed.",
    "Object ground-truth evaluation not performed."
])

summary_text = "\n".join(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary_text,
    encoding="utf-8"
)

print("\n" + summary_text)

# 8. Visualization dashboard

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 9),
    constrained_layout=True
)

fig.suptitle(
    "RoadVision AI - Object Detection Analysis",
    fontsize=20
)

# Chart 1 - Object distribution

names = class_df["Object"].tolist()
counts = class_df["Count"].tolist()

bars = axes[0, 0].bar(
    names,
    counts,
    color="seagreen"
)

axes[0, 0].bar_label(bars, padding=3)
axes[0, 0].set_title("Detected Object Distribution")
axes[0, 0].set_ylabel("Detection Count")
axes[0, 0].tick_params(axis="x", rotation=30)
axes[0, 0].margins(y=0.15)

# Chart 2 - Confidence distribution

axes[0, 1].hist(
    confidence_values,
    bins=10,
    range=(0, 100),
    color="royalblue",
    edgecolor="black"
)

axes[0, 1].set_title("Confidence Distribution")
axes[0, 1].set_xlabel("Confidence (%)")
axes[0, 1].set_ylabel("Detection Count")

# Chart 3 - Image-wise object count

axes[1, 0].plot(
    image_df["Total Objects"],
    color="darkorange"
)

axes[1, 0].set_title("Objects Across Road Images")
axes[1, 0].set_xlabel("Image Index")
axes[1, 0].set_ylabel("Detected Objects")

# Chart 4 - Prediction performance

axes[1, 1].plot(
    processing_times,
    color="purple",
    label="Prediction Time"
)

axes[1, 1].axhline(
    average_time,
    color="red",
    linestyle="--",
    label=f"Average: {average_time:.2f} ms"
)

axes[1, 1].set_title("Prediction Performance")
axes[1, 1].set_xlabel("Image Index")
axes[1, 1].set_ylabel("Time (ms)")
axes[1, 1].legend()

plt.savefig(
    OUTPUT_DIR / "object_analysis_dashboard.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nAll outputs saved successfully")
print("Output folder:", OUTPUT_DIR)

plt.show()