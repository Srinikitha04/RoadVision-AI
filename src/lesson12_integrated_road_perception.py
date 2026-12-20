import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# ==========================================
# ROADVISION AI
# Step 27 - Integrated Road Perception
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"

OUTPUT_DIR = ROOT / "outputs/integrated_perception"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load existing results

IMAGE_NAME = "um_000000.png"

image_path = IMAGE_DIR / IMAGE_NAME

lane_path = ROOT / "outputs/improved_lane_mask.png"

object_path = (
    ROOT / "outputs/object_detection_analysis/"
    "all_object_detections.csv"
)

original_path = (
    ROOT / "outputs/object_detection/original_road.png"
)

required_files = [
    image_path,
    lane_path,
    object_path,
    original_path
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

image = cv2.imread(str(image_path))

lane_mask = cv2.imread(
    str(lane_path),
    cv2.IMREAD_GRAYSCALE
)

previous_image = cv2.imread(str(original_path))

if image is None or lane_mask is None:
    raise ValueError("Unable to load image or lane mask")

if previous_image is None:
    raise ValueError("Previous road image unavailable")

if not np.array_equal(image, previous_image):
    raise ValueError("Original road images do not match")

h, w = image.shape[:2]

if lane_mask.shape != (h, w):
    raise ValueError("Lane mask dimensions do not match")

lane_mask = np.where(
    lane_mask > 0, 255, 0
).astype(np.uint8)

# 2. Load object detections

detections = pd.read_csv(object_path)

detections = detections[
    detections["Image"] == IMAGE_NAME
].copy()

# 3. Generate lane overlay

lane_overlay = image.copy()

lane_overlay[lane_mask > 0] = (0, 255, 0)

lane_result = cv2.addWeighted(
    image, 0.70,
    lane_overlay, 0.30,
    0
)

contours, _ = cv2.findContours(
    lane_mask.copy(),
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

cv2.drawContours(
    lane_result,
    contours,
    -1,
    (0, 200, 0),
    2
)

# 4. Initialize integrated output

integrated = lane_result.copy()

object_result = image.copy()

object_mask = np.zeros_like(lane_mask)

object_counts = Counter()

inside_count = 0
outside_count = 0
unknown_count = 0

lane_available = np.any(lane_mask > 0)

report_rows = []

# 5. Process detected objects

for _, row in detections.iterrows():

    name = str(row["Object"])

    confidence = float(row["Confidence (%)"])

    x1 = int(np.clip(row["X1"], 0, w - 1))
    y1 = int(np.clip(row["Y1"], 0, h - 1))
    x2 = int(np.clip(row["X2"], 0, w - 1))
    y2 = int(np.clip(row["Y2"], 0, h - 1))

    if x2 <= x1 or y2 <= y1:
        continue

    object_counts[name] += 1

    # Bottom-center point of bounding box

    cx = (x1 + x2) // 2
    cy = y2

    # Lane-position estimation

    if not lane_available or name in [
        "traffic light", "stop sign"
    ]:

        position = "Unknown"
        color = (0, 165, 255)
        unknown_count += 1

    elif lane_mask[cy, cx] > 0:

        position = "Inside estimated lane"
        color = (0, 0, 255)
        inside_count += 1

    else:

        position = "Outside estimated lane"
        color = (255, 255, 0)
        outside_count += 1

    # Draw object bounding boxes

    cv2.rectangle(
        integrated,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.rectangle(
        object_result,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.rectangle(
        object_mask,
        (x1, y1),
        (x2, y2),
        255,
        -1
    )

    label = f"{name}: {confidence:.1f}%"

    for canvas in [integrated, object_result]:

        cv2.putText(
            canvas,
            label,
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    cv2.circle(
        integrated,
        (cx, cy),
        5,
        color,
        -1
    )

    report_rows.append({
        "Image": IMAGE_NAME,
        "Object": name,
        "Confidence (%)": confidence,
        "Center X": cx,
        "Bottom Y": cy,
        "Estimated Lane Position": position
    })

# 6. Display perception status

total_objects = sum(object_counts.values())

lane_status = (
    "Estimated"
    if lane_available
    else "Uncertain"
)

status_lines = [
    "RoadVision AI - Integrated Perception",
    f"Lane: {lane_status}",
    f"Objects: {total_objects}",
    f"Inside lane: {inside_count}",
    f"Outside lane: {outside_count}",
    f"Unknown: {unknown_count}"
]

for i, text in enumerate(status_lines):

    y = 22 + i * 21

    cv2.putText(
        integrated,
        text,
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (0, 0, 0),
        3,
        cv2.LINE_AA
    )

    cv2.putText(
        integrated,
        text,
        (12, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

# 7. Lane and object region overlap

overlap_mask = cv2.bitwise_and(
    lane_mask,
    object_mask
)

overlap_result = image.copy()

overlap_result[overlap_mask > 0] = (
    0, 0, 255
)

overlap_result = cv2.addWeighted(
    image, 0.50,
    overlap_result, 0.50,
    0
)

# 8. Save output images

outputs = {
    "original_road.png": image,
    "lane_region.png": lane_mask,
    "lane_detection.png": lane_result,
    "object_detection.png": object_result,
    "object_region_mask.png": object_mask,
    "lane_object_overlap.png": overlap_result,
    "integrated_perception.png": integrated
}

for name, output in outputs.items():

    if not cv2.imwrite(
        str(OUTPUT_DIR / name),
        output
    ):
        raise IOError(f"Unable to save {name}")

# 9. Save object position report

columns = [
    "Image",
    "Object",
    "Confidence (%)",
    "Center X",
    "Bottom Y",
    "Estimated Lane Position"
]

report_df = pd.DataFrame(
    report_rows,
    columns=columns
)

report_df.to_csv(
    OUTPUT_DIR / "integrated_object_report.csv",
    index=False
)

# 10. Summary

lane_coverage = (
    np.count_nonzero(lane_mask)
    / (h * w)
) * 100

summary = [
    "========== ROADVISION AI ==========",
    "Step 27 - Integrated Road Perception",
    "",
    f"Image: {IMAGE_NAME}",
    f"Resolution: {w} x {h}",
    f"Lane status: {lane_status}",
    f"Lane image coverage: {lane_coverage:.2f}%",
    f"Total detected objects: {total_objects}",
    f"Inside estimated lane: {inside_count}",
    f"Outside estimated lane: {outside_count}",
    f"Unknown position: {unknown_count}",
    "",
    "========== OBJECT COUNTS =========="
]

for name, count in object_counts.most_common():

    summary.append(f"{name}: {count}")

summary.extend([
    "",
    "Integration uses saved detection results.",
    "Lane position is a 2D image-based estimate.",
    "Bounding box overlap is not collision risk.",
    "Physical distance is not estimated.",
    "Research prototype only."
])

summary_text = "\n".join(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary_text,
    encoding="utf-8"
)

print("\n" + summary_text)

# 11. Visualization dashboard

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 9),
    constrained_layout=True
)

fig.suptitle(
    "RoadVision AI - Integrated Road Perception",
    fontsize=20
)

panels = [
    (image, "Original Road"),
    (lane_mask, "Estimated Lane Region"),
    (lane_result, "Lane Detection"),
    (object_result, "YOLO Object Detection"),
    (overlap_result, "Lane-Object Overlap"),
    (integrated, "Integrated Road Perception")
]

for ax, (img, title) in zip(
    axes.flat, panels
):

    if img.ndim == 2:

        ax.imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=255
        )

    else:

        ax.imshow(
            cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )
        )

    ax.set_title(title)
    ax.axis("off")

plt.savefig(
    OUTPUT_DIR / "integrated_dashboard.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nAll outputs saved successfully")
print("Output folder:", OUTPUT_DIR)

plt.show()