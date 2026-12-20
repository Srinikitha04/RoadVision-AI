
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# ROADVISION AI
# Step 24.4 - Shadow-Robust Lane Detection
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
GT_DIR = ROOT / "data/kitti/data_road/training/gt_image_2"

BASELINE_CSV = (
    ROOT / "outputs/batch_evaluation/lane_metrics.csv"
)

OUTPUT_DIR = ROOT / "outputs/shadow_robust"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not BASELINE_CSV.exists():
    raise FileNotFoundError("Baseline CSV not found")

baseline = pd.read_csv(BASELINE_CSV)

clahe = cv2.createCLAHE(
    clipLimit=2.5,
    tileGridSize=(8, 8)
)

# ==========================================
# 1. Shadow enhancement
# ==========================================

def enhance_image(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    return enhanced


# ==========================================
# 2. Lane detection
# ==========================================

def detect_lane(image, enhanced_mode=False):

    h, w = image.shape[:2]

    center = w / 2

    bottom_y = h - 1
    top_y = int(h * 0.60)

    if enhanced_mode:
        working = enhance_image(image)
    else:
        working = image.copy()

    gray = cv2.cvtColor(
        working,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(blur, 50, 150)

    hls = cv2.cvtColor(
        working,
        cv2.COLOR_BGR2HLS
    )

    white_threshold = 155 if enhanced_mode else 175

    white = cv2.inRange(
        hls,
        np.array([0, white_threshold, 0]),
        np.array([180, 255, 110])
    )

    yellow = cv2.inRange(
        hls,
        np.array([15, 70, 90]),
        np.array([40, 255, 255])
    )

    color_mask = cv2.bitwise_or(
        white, yellow
    )

    # Region of interest
    roi = np.zeros_like(gray)

    polygon = np.array([[
        (int(w * 0.08), h - 1),
        (int(w * 0.40), int(h * 0.55)),
        (int(w * 0.60), int(h * 0.55)),
        (int(w * 0.95), h - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(roi, polygon, 255)

    markings = cv2.bitwise_and(
        color_mask, roi
    )

    expanded = cv2.dilate(
        markings,
        np.ones((5, 5), np.uint8)
    )

    roi_edges = cv2.bitwise_and(
        edges, expanded
    )

    roi_edges = cv2.bitwise_and(
        roi_edges, roi
    )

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

    if lines is not None:

        for x1, y1, x2, y2 in np.asarray(
            lines
        ).reshape(-1, 4):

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

            if not (
                0 <= xb < w and
                0 <= xt < w
            ):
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

    left_estimates = estimate_boundaries(
        left_candidates
    )

    right_estimates = estimate_boundaries(
        right_candidates
    )

    best_pair = None
    best_score = -np.inf

    # Select geometrically plausible lane pair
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

            if not (
                w * 0.12 < bottom_width < w * 0.70
            ):
                continue

            if not 0 < top_width < bottom_width:
                continue

            if not all(
                0 <= x < w
                for x in [lb, rb, lt, rt]
            ):
                continue

            lane_center = (lb + rb) / 2

            offset = abs(
                lane_center - center
            ) / w

            support = (
                left["support"] +
                right["support"]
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

    result = image.copy()

    if best_pair is not None:

        left, right = best_pair

        lane_polygon = np.array([[
            left["bottom"],
            left["top"],
            right["top"],
            right["bottom"]
        ]], dtype=np.int32)

        cv2.fillPoly(
            lane_mask, lane_polygon, 255
        )

        overlay = image.copy()

        cv2.fillPoly(
            overlay,
            lane_polygon,
            (0, 255, 0)
        )

        result = cv2.addWeighted(
            image, 0.70,
            overlay, 0.30, 0
        )

        cv2.line(
            result,
            left["bottom"],
            left["top"],
            (255, 0, 0), 4
        )

        cv2.line(
            result,
            right["bottom"],
            right["top"],
            (0, 0, 255), 4
        )

        status = "Lane pair estimated"

    else:

        status = "Lane uncertain"

    return lane_mask, result, status


# ==========================================
# 3. Baseline with shadow fallback
# ==========================================

def shadow_robust_detection(image):

    mask, result, status = detect_lane(
        image,
        enhanced_mode=False
    )

    method = "Original"

    # Use enhancement when original detection fails
    if status == "Lane uncertain":

        mask, result, status = detect_lane(
            image,
            enhanced_mode=True
        )

        method = "CLAHE fallback"

    return mask, result, status, method


# ==========================================
# 4. Evaluation metrics
# ==========================================

def evaluate(mask, gt):

    valid = gt[:, :, 2] > 0

    actual = (
        (gt[:, :, 0] > 0) & valid
    )

    predicted = (
        (mask > 0) & valid
    )

    tp = np.count_nonzero(
        predicted & actual
    )

    fp = np.count_nonzero(
        predicted & ~actual & valid
    )

    fn = np.count_nonzero(
        ~predicted & actual
    )

    def divide(a, b):
        return a / b * 100 if b else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "F1 Score": divide(
            2 * tp,
            2 * tp + fp + fn
        )
    }


# ==========================================
# 5. Batch evaluation
# ==========================================

records = []

skipped = 0

total = len(baseline)

print("\n========== ROADVISION AI ==========")
print("Shadow-Robust Lane Detection")
print("Total images:", total)

for index, row in baseline.iterrows():

    image_name = str(row["Image"])

    image_path = IMAGE_DIR / image_name

    gt_name = image_name.replace(
        "um_", "um_lane_", 1
    )

    gt_path = GT_DIR / gt_name

    image = cv2.imread(str(image_path))
    gt = cv2.imread(str(gt_path))

    if image is None or gt is None:

        skipped += 1
        print("Skipped:", image_name)
        continue

    if image.shape[:2] != gt.shape[:2]:

        skipped += 1
        continue

    start = time.perf_counter()

    mask, result, status, method = (
        shadow_robust_detection(image)
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    metrics = evaluate(mask, gt)

    old_iou = float(row["IoU"])

    records.append({
        "Image": image_name,
        "Status": status,
        "Method": method,
        "Baseline IoU": old_iou,
        "IoU": metrics["IoU"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1 Score": metrics["F1 Score"],
        "Processing Time (ms)": elapsed,
        "IoU Improvement": (
            metrics["IoU"] - old_iou
        )
    })

    print(
        f"[{index + 1}/{total}] "
        f"{image_name} | "
        f"IoU: {metrics['IoU']:.2f}% | "
        f"{method}"
    )

results = pd.DataFrame(records)

if results.empty:
    raise ValueError("No images evaluated")

results.to_csv(
    OUTPUT_DIR / "shadow_robust_metrics.csv",
    index=False
)

# ==========================================
# 6. Compare matching baseline results
# ==========================================

matched_baseline = baseline[
    baseline["Image"].isin(results["Image"])
]

metric_names = [
    "IoU",
    "Precision",
    "Recall",
    "F1 Score"
]

old_values = [
    matched_baseline[m].mean()
    for m in metric_names
]

new_values = [
    results[m].mean()
    for m in metric_names
]

old_failed = int(
    (matched_baseline["IoU"] == 0).sum()
)

new_failed = int(
    (results["IoU"] == 0).sum()
)

recovered = results[
    (results["Baseline IoU"] == 0)
    & (results["IoU"] > 0)
]

recovered.to_csv(
    OUTPUT_DIR / "recovered_images.csv",
    index=False
)

previous_failures = results[
    results["Baseline IoU"] == 0
]

previous_failures.to_csv(
    OUTPUT_DIR / "previous_failure_results.csv",
    index=False
)

improved = int(
    (results["IoU Improvement"] > 0.01).sum()
)

degraded = int(
    (results["IoU Improvement"] < -0.01).sum()
)

unchanged = len(results) - improved - degraded

# ==========================================
# 7. Performance comparison charts
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 9),
    constrained_layout=True
)

x = np.arange(len(metric_names))
width = 0.35

bars1 = axes[0, 0].bar(
    x - width / 2,
    old_values,
    width,
    label="Baseline",
    color="royalblue"
)

bars2 = axes[0, 0].bar(
    x + width / 2,
    new_values,
    width,
    label="Shadow Robust",
    color="seagreen"
)

axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(metric_names)
axes[0, 0].set_ylim(0, 115)
axes[0, 0].set_ylabel("Percentage")
axes[0, 0].set_title("Metric Comparison")
axes[0, 0].legend()

axes[0, 0].bar_label(
    bars1, fmt="%.1f", padding=2
)

axes[0, 0].bar_label(
    bars2, fmt="%.1f", padding=2
)

# Image-wise comparison
axes[0, 1].plot(
    results["Baseline IoU"].to_numpy(),
    label="Baseline",
    color="royalblue"
)

axes[0, 1].plot(
    results["IoU"].to_numpy(),
    label="Shadow Robust",
    color="seagreen",
    linestyle="--"
)

axes[0, 1].set_title("IoU Across Images")
axes[0, 1].set_xlabel("Image Number")
axes[0, 1].set_ylabel("IoU (%)")
axes[0, 1].legend()

# Failure count comparison
bars3 = axes[1, 0].bar(
    ["Baseline", "Shadow Robust"],
    [old_failed, new_failed],
    color=["royalblue", "seagreen"]
)

axes[1, 0].bar_label(
    bars3, padding=3
)

axes[1, 0].set_ylim(
    0, max(old_failed, new_failed) + 2
)

axes[1, 0].set_title("Zero IoU Images")
axes[1, 0].set_ylabel("Image Count")

# Improvement categories
bars4 = axes[1, 1].bar(
    ["Improved", "Unchanged", "Degraded"],
    [improved, unchanged, degraded],
    color=["green", "gray", "red"]
)

axes[1, 1].bar_label(
    bars4, padding=3
)

axes[1, 1].set_ylim(
    0,
    max(improved, unchanged, degraded) + 10
)

axes[1, 1].set_title("Image-wise Improvement")
axes[1, 1].set_ylabel("Image Count")

fig.suptitle(
    "RoadVision AI - Shadow-Robust Lane Detection",
    fontsize=20
)

fig.savefig(
    OUTPUT_DIR / "performance_comparison.png",
    dpi=150
)

# ==========================================
# 8. Visualize previous failed images
# ==========================================

selected = previous_failures.head(7)

if not selected.empty:

    fig2, axes2 = plt.subplots(
        len(selected), 4,
        figsize=(18, 2.8 * len(selected)),
        squeeze=False,
        constrained_layout=True
    )

    for i, (_, row) in enumerate(
        selected.iterrows()
    ):

        image_name = row["Image"]

        image = cv2.imread(
            str(IMAGE_DIR / image_name)
        )

        gt_name = image_name.replace(
            "um_", "um_lane_", 1
        )

        gt = cv2.imread(
            str(GT_DIR / gt_name)
        )

        if image is None or gt is None:

            for ax in axes2[i]:
                ax.axis("off")

            continue

        enhanced = enhance_image(image)

        _, old_result, _ = detect_lane(
            image, enhanced_mode=False
        )

        _, new_result, _, _ = (
            shadow_robust_detection(image)
        )

        panels = [
            (image, image_name),
            (enhanced, "CLAHE Enhanced"),
            (
                old_result,
                f"Baseline: {row['Baseline IoU']:.2f}%"
            ),
            (
                new_result,
                f"New IoU: {row['IoU']:.2f}%"
            )
        ]

        for ax, (img, title) in zip(
            axes2[i], panels
        ):

            ax.imshow(
                cv2.cvtColor(
                    img, cv2.COLOR_BGR2RGB
                )
            )

            ax.set_title(title)
            ax.axis("off")

        cv2.imwrite(
            str(
                OUTPUT_DIR /
                f"shadow_robust_{image_name}"
            ),
            new_result
        )

    fig2.suptitle(
        "RoadVision AI - Previous Failure Comparison",
        fontsize=20
    )

    fig2.savefig(
        OUTPUT_DIR / "shadow_visual_comparison.png",
        dpi=150
    )

# ==========================================
# 9. Final report
# ==========================================

old_mean = matched_baseline["IoU"].mean()
new_mean = results["IoU"].mean()

report = f"""
========== ROADVISION AI ==========
SHADOW-ROBUST LANE DETECTION REPORT

Total evaluated images: {len(results)}
Skipped images: {skipped}

Baseline Average IoU: {old_mean:.2f}%
New Average IoU: {new_mean:.2f}%

IoU Change: {new_mean - old_mean:+.2f} percentage points

Baseline Zero IoU Images: {old_failed}
New Zero IoU Images: {new_failed}

Previously failed images with positive IoU: {len(recovered)}

Improved Images: {improved}
Unchanged Images: {unchanged}
Degraded Images: {degraded}

CLAHE fallback attempts:
{(results['Method'] == 'CLAHE fallback').sum()}

Average Precision: {results['Precision'].mean():.2f}%
Average Recall: {results['Recall'].mean():.2f}%
Average F1 Score: {results['F1 Score'].mean():.2f}%

Average Processing Time:
{results['Processing Time (ms)'].mean():.2f} ms

Note:
These are development dataset results.
Independent validation is still required.
"""

(OUTPUT_DIR / "shadow_robust_summary.txt").write_text(
    report,
    encoding="utf-8"
)

print(report)

print("All outputs saved successfully")
print("Output folder:", OUTPUT_DIR)

plt.show()
