import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# ROADVISION AI
# Step 24 - Batch Lane Evaluation
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
GT_DIR = ROOT / "data/kitti/data_road/training/gt_image_2"

OUTPUT_DIR = ROOT / "outputs/batch_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. Improved Lane Detection Algorithm
# ==========================================

def detect_lane(image):

    start = time.perf_counter()

    h, w = image.shape[:2]
    center = w / 2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # White and yellow marking extraction
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

    white = cv2.inRange(
        hls,
        np.array([0, 175, 0]),
        np.array([180, 255, 110])
    )

    yellow = cv2.inRange(
        hls,
        np.array([15, 70, 90]),
        np.array([40, 255, 255])
    )

    color_mask = cv2.bitwise_or(white, yellow)

    # Region of Interest
    roi = np.zeros_like(gray)

    polygon = np.array([[
        (int(w * 0.08), h - 1),
        (int(w * 0.40), int(h * 0.55)),
        (int(w * 0.60), int(h * 0.55)),
        (int(w * 0.95), h - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(roi, polygon, 255)

    markings = cv2.bitwise_and(color_mask, roi)

    expanded = cv2.dilate(
        markings,
        np.ones((5, 5), np.uint8)
    )

    roi_edges = cv2.bitwise_and(edges, expanded)
    roi_edges = cv2.bitwise_and(roi_edges, roi)

    # Hough Transform
    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=15,
        minLineLength=10,
        maxLineGap=35
    )

    left_candidates = []
    right_candidates = []

    bottom_y = h - 1
    top_y = int(h * 0.60)

    # Filter lane candidates
    if lines is not None:

        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):

            dx = float(x2 - x1)
            dy = float(y2 - y1)

            if abs(dy) < 6:
                continue

            length = np.hypot(dx, dy)

            if length < 12:
                continue

            a = dx / dy
            b = x1 - a * y1

            if abs(a) > 3:
                continue

            xb = a * bottom_y + b
            xt = a * top_y + b

            if not (0 <= xb < w and 0 <= xt < w):
                continue

            candidate = (a, b, length, xb)

            if xb < center:
                left_candidates.append(candidate)
            else:
                right_candidates.append(candidate)

    # Group nearby line segments
    def estimate_boundaries(candidates):

        estimates = []

        for seed in candidates:

            nearby = [
                c for c in candidates
                if abs(c[3] - seed[3]) < w * 0.035
                and abs(c[0] - seed[0]) < 0.35
            ]

            weights = [c[2] for c in nearby]

            a = np.average(
                [c[0] for c in nearby],
                weights=weights
            )

            b = np.average(
                [c[1] for c in nearby],
                weights=weights
            )

            xb = int(a * bottom_y + b)
            xt = int(a * top_y + b)

            estimates.append({
                "bottom": (xb, bottom_y),
                "top": (xt, top_y),
                "support": sum(weights)
            })

        return estimates

    left_estimates = estimate_boundaries(left_candidates)
    right_estimates = estimate_boundaries(right_candidates)

    # Select best lane pair
    best_pair = None
    best_score = -np.inf

    for left in left_estimates:

        for right in right_estimates:

            lb = left["bottom"][0]
            rb = right["bottom"][0]

            lt = left["top"][0]
            rt = right["top"][0]

            bottom_width = rb - lb
            top_width = rt - lt

            if not lb < center < rb:
                continue

            if not w * 0.12 < bottom_width < w * 0.70:
                continue

            if not 0 < top_width < bottom_width:
                continue

            if not all(0 <= x < w for x in [lb, rb, lt, rt]):
                continue

            lane_center = (lb + rb) / 2

            offset = abs(lane_center - center) / w

            support = (
                left["support"] + right["support"]
            ) / w

            score = (
                min(support, 3.0)
                - 2.0 * offset
                - bottom_width / w
            )

            if score > best_score:
                best_score = score
                best_pair = (left, right)

    # Generate predicted lane mask
    lane_mask = np.zeros_like(gray)

    if best_pair is not None:

        left, right = best_pair

        lane_polygon = np.array([[
            left["bottom"],
            left["top"],
            right["top"],
            right["bottom"]
        ]], dtype=np.int32)

        cv2.fillPoly(lane_mask, lane_polygon, 255)

        status = "Lane pair estimated"

    else:

        status = "Lane uncertain"

    elapsed = (time.perf_counter() - start) * 1000

    return lane_mask, status, elapsed


# ==========================================
# 2. Evaluation Metrics
# ==========================================

def evaluate_lane(lane_mask, gt):

    valid = gt[:, :, 2] > 0

    actual = (gt[:, :, 0] > 0) & valid
    predicted = (lane_mask > 0) & valid

    tp = np.count_nonzero(predicted & actual)
    fp = np.count_nonzero(predicted & ~actual & valid)
    fn = np.count_nonzero(~predicted & actual)

    def divide(a, b):
        return a / b if b > 0 else 0.0

    iou = divide(tp, tp + fp + fn)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)

    return iou, precision, recall, f1


# ==========================================
# 3. Batch Evaluation
# ==========================================

gt_files = sorted(GT_DIR.glob("um_lane_*.png"))

if not gt_files:
    raise FileNotFoundError("Lane ground truth files not found")

results = []
skipped = 0

print("\n========== ROADVISION AI ==========")
print("BATCH LANE EVALUATION")
print("Total lane ground truth files:", len(gt_files))
print("-----------------------------------")

for index, gt_path in enumerate(gt_files, start=1):

    image_name = gt_path.name.replace(
        "um_lane_", "um_", 1
    )

    image_path = IMAGE_DIR / image_name

    image = cv2.imread(str(image_path))
    gt = cv2.imread(str(gt_path))

    if image is None or gt is None:

        print("Skipped:", image_name)
        skipped += 1
        continue

    if image.shape[:2] != gt.shape[:2]:

        print("Shape mismatch:", image_name)
        skipped += 1
        continue

    lane_mask, status, elapsed = detect_lane(image)

    iou, precision, recall, f1 = evaluate_lane(
        lane_mask, gt
    )

    results.append({
        "Image": image_name,
        "Status": status,
        "IoU": iou * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Processing Time (ms)": elapsed
    })

    print(
        f"[{index}/{len(gt_files)}] "
        f"{image_name} | "
        f"IoU: {iou * 100:.2f}% | "
        f"F1: {f1 * 100:.2f}% | "
        f"{status}"
    )


# ==========================================
# 4. Save Evaluation Results
# ==========================================

if not results:
    raise RuntimeError("No valid images evaluated")

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "lane_metrics.csv"

df.to_csv(csv_path, index=False)

successful = (
    df["Status"] == "Lane pair estimated"
).sum()

failed = len(df) - successful

average_iou = df["IoU"].mean()
average_precision = df["Precision"].mean()
average_recall = df["Recall"].mean()
average_f1 = df["F1 Score"].mean()
average_time = df["Processing Time (ms)"].mean()

best = df.loc[df["IoU"].idxmax()]
worst = df.loc[df["IoU"].idxmin()]

summary = f"""
========== FINAL EVALUATION ==========

Total ground truth files: {len(gt_files)}
Total evaluated images: {len(df)}
Skipped images: {skipped}

Lane pairs estimated: {successful}
Uncertain detections: {failed}

Average IoU: {average_iou:.2f}%
Average Precision: {average_precision:.2f}%
Average Recall: {average_recall:.2f}%
Average F1 Score: {average_f1:.2f}%

Average processing time: {average_time:.2f} ms

Best image: {best['Image']}
Best IoU: {best['IoU']:.2f}%

Worst image: {worst['Image']}
Worst IoU: {worst['IoU']:.2f}%
"""

print(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)


# ==========================================
# 5. Performance Visualization
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

metrics = [
    "IoU",
    "Precision",
    "Recall",
    "F1 Score"
]

averages = [
    average_iou,
    average_precision,
    average_recall,
    average_f1
]

bars = axes[0, 0].bar(metrics, averages)

axes[0, 0].set_title("Average Evaluation Metrics")
axes[0, 0].set_ylabel("Percentage")
axes[0, 0].set_ylim(0, 110)
axes[0, 0].bar_label(bars, fmt="%.2f%%")

axes[0, 1].plot(
    range(1, len(df) + 1),
    df["IoU"]
)

axes[0, 1].set_title("IoU Across Road Images")
axes[0, 1].set_xlabel("Image Number")
axes[0, 1].set_ylabel("IoU (%)")
axes[0, 1].set_ylim(0, 100)

axes[1, 0].hist(
    df["IoU"],
    bins=10,
    range=(0, 100),
    edgecolor="black"
)

axes[1, 0].set_title("IoU Distribution")
axes[1, 0].set_xlabel("IoU (%)")
axes[1, 0].set_ylabel("Image Count")

axes[1, 1].bar(
    ["Estimated", "Uncertain"],
    [successful, failed]
)

axes[1, 1].set_title("Lane Detection Status")
axes[1, 1].set_ylabel("Image Count")

fig.suptitle(
    "RoadVision AI - Batch Lane Evaluation",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "performance_chart.png",
    dpi=150
)

print("\nAll evaluation outputs saved successfully")
print("Output folder:", OUTPUT_DIR)

plt.show()