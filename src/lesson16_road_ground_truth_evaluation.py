import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# ROADVISION AI
# Step 31 - Road Ground Truth Evaluation
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

GT_DIR = ROOT / "data/kitti/data_road/training/gt_image_2"

ROAD_DIR = ROOT / "outputs/road_segmentation"
BOUNDARY_DIR = ROOT / "outputs/road_boundaries"

OUTPUT_DIR = ROOT / "outputs/road_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAME = "um_000000.png"
GT_NAME = "um_road_000000.png"

# 1. Load images
image = cv2.imread(
    str(ROAD_DIR / "original_road.png")
)

ground_truth = cv2.imread(
    str(GT_DIR / GT_NAME)
)

raw_mask = cv2.imread(
    str(ROAD_DIR / "road_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

refined_mask = cv2.imread(
    str(BOUNDARY_DIR / "refined_road_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

if any(x is None for x in [
    image,
    ground_truth,
    raw_mask,
    refined_mask
]):
    raise FileNotFoundError(
        "Required image or ground truth is missing."
    )

h, w = image.shape[:2]

for item in [
    ground_truth,
    raw_mask,
    refined_mask
]:
    if item.shape[:2] != (h, w):
        raise ValueError("Image resolution mismatch.")

# 2. Decode KITTI ground truth
# OpenCV uses BGR color order.
# Magenta = Road
# Red = Valid non-road
# Black = Unlabeled

blue, green, red = cv2.split(ground_truth)

gt_mask = (
    (blue == 255) &
    (green == 0) &
    (red == 255)
)

non_road = (
    (blue == 0) &
    (green == 0) &
    (red == 255)
)

valid_mask = gt_mask | non_road

if not np.any(gt_mask):
    raise ValueError(
        "No road pixels found in KITTI ground truth."
    )

if not np.any(non_road):
    raise ValueError(
        "No valid background pixels found."
    )

# 3. Evaluation function
def evaluate(prediction):

    pred = prediction > 127

    tp = int(np.sum(
        pred & gt_mask & valid_mask
    ))

    fp = int(np.sum(
        pred & ~gt_mask & valid_mask
    ))

    fn = int(np.sum(
        ~pred & gt_mask & valid_mask
    ))

    tn = int(np.sum(
        ~pred & ~gt_mask & valid_mask
    ))

    def divide(a, b):
        return a / b if b else 0

    iou = divide(tp, tp + fp + fn)

    precision = divide(tp, tp + fp)

    recall = divide(tp, tp + fn)

    f1 = divide(
        2 * precision * recall,
        precision + recall
    )

    accuracy = divide(
        tp + tn,
        tp + tn + fp + fn
    )

    return {
        "IoU": iou * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Pixel Accuracy": accuracy * 100,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


# 4. Evaluate both predictions
raw_results = evaluate(raw_mask)
refined_results = evaluate(refined_mask)

df = pd.DataFrame([
    {
        "Method": "GrabCut",
        **raw_results
    },
    {
        "Method": "Refined Road Mask",
        **refined_results
    }
])

df.to_csv(
    OUTPUT_DIR / "road_metrics.csv",
    index=False
)

# 5. Pixel-wise error visualization
pred = refined_mask > 127

error_map = np.zeros_like(image)

# Green: True positive
error_map[
    pred & gt_mask & valid_mask
] = (0, 255, 0)

# Red: False positive
error_map[
    pred & ~gt_mask & valid_mask
] = (0, 0, 255)

# Blue: False negative
error_map[
    ~pred & gt_mask & valid_mask
] = (255, 0, 0)

# Gray: Unlabeled region
error_map[~valid_mask] = (100, 100, 100)

# 6. Ground truth visualization
gt_binary = (
    gt_mask.astype(np.uint8) * 255
)

gt_overlay = image.copy()
gt_overlay[gt_mask] = (0, 255, 0)

gt_overlay = cv2.addWeighted(
    image, 0.6,
    gt_overlay, 0.4,
    0
)

# 7. Save images
images = {
    "ground_truth_mask.png": gt_binary,
    "ground_truth_overlay.png": gt_overlay,
    "pixel_error_map.png": error_map
}

for name, output in images.items():
    if not cv2.imwrite(
        str(OUTPUT_DIR / name),
        output
    ):
        raise IOError(f"Unable to save {name}")

# 8. Calculate improvement
iou_change = (
    refined_results["IoU"] -
    raw_results["IoU"]
)

# 9. Generate summary
summary = f"""
========== ROADVISION AI ==========
Step 31 - Road Ground Truth Evaluation

Image: {IMAGE_NAME}
Ground truth: {GT_NAME}
Resolution: {w} x {h}

Valid pixels: {np.sum(valid_mask)}
Ignored pixels: {np.sum(~valid_mask)}

========== GRABCUT ==========
IoU: {raw_results['IoU']:.2f}%
Precision: {raw_results['Precision']:.2f}%
Recall: {raw_results['Recall']:.2f}%
F1 Score: {raw_results['F1 Score']:.2f}%
Pixel Accuracy: {raw_results['Pixel Accuracy']:.2f}%

========== REFINED ROAD MASK ==========
IoU: {refined_results['IoU']:.2f}%
Precision: {refined_results['Precision']:.2f}%
Recall: {refined_results['Recall']:.2f}%
F1 Score: {refined_results['F1 Score']:.2f}%
Pixel Accuracy: {refined_results['Pixel Accuracy']:.2f}%

True Positive: {refined_results['TP']}
False Positive: {refined_results['FP']}
False Negative: {refined_results['FN']}
True Negative: {refined_results['TN']}

IoU change: {iou_change:+.2f} percentage points

Evaluation performed on one development image.
Unlabeled pixels excluded.
Independent dataset validation is pending.
Research prototype only.
"""

print(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

# 10. Evaluation dashboard
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 9)
)

panels = [
    (image, "Original Road"),
    (gt_binary, "KITTI Ground Truth"),
    (raw_mask, "GrabCut Prediction"),
    (refined_mask, "Refined Road Mask"),
    (
        error_map,
        "Error Map: Green TP | Red FP | Blue FN"
    )
]

for ax, (img, title) in zip(
    axes.flat[:5],
    panels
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

# 11. Metric comparison chart
metrics = [
    "IoU",
    "Precision",
    "Recall",
    "F1 Score",
    "Pixel Accuracy"
]

x = np.arange(len(metrics))
width = 0.35

ax = axes[1, 2]

bars1 = ax.bar(
    x - width / 2,
    [raw_results[m] for m in metrics],
    width,
    label="GrabCut",
    color="royalblue"
)

bars2 = ax.bar(
    x + width / 2,
    [refined_results[m] for m in metrics],
    width,
    label="Refined Mask",
    color="seagreen"
)

ax.bar_label(bars1, fmt="%.1f", fontsize=8)
ax.bar_label(bars2, fmt="%.1f", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(
    metrics,
    rotation=25
)

ax.set_ylim(0, 115)
ax.set_ylabel("Percentage (%)")
ax.set_title("Road Segmentation Performance")
ax.legend()

fig.suptitle(
    "RoadVision AI - Road Ground Truth Evaluation",
    fontsize=18
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

plt.savefig(
    OUTPUT_DIR / "road_evaluation_dashboard.png",
    dpi=150
)

print("All evaluation outputs saved successfully.")
print(f"Output folder: {OUTPUT_DIR}")

plt.show()