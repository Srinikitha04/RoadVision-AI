
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# ROADVISION AI
# Step 24.3 - Failure Analysis
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
GT_DIR = ROOT / "data/kitti/data_road/training/gt_image_2"

CSV_PATH = ROOT / "outputs/batch_evaluation/lane_metrics.csv"

OUTPUT_DIR = ROOT / "outputs/failure_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load evaluation results
if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required_columns = [
    "Image", "Status", "IoU",
    "Precision", "Recall", "F1 Score",
    "Processing Time (ms)"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["IoU"] = pd.to_numeric(df["IoU"], errors="coerce")
df = df.dropna(subset=["IoU"])

if df.empty:
    raise ValueError("No valid evaluation records found")

# 2. Identify best and worst images
best = df.nlargest(3, "IoU")
worst = df.nsmallest(3, "IoU")

uncertain = df[
    df["Status"].str.contains(
        "uncertain", case=False, na=False
    )
]

low_iou = df[df["IoU"] < 50]

# 3. Save analysis reports
best.to_csv(
    OUTPUT_DIR / "best_images.csv", index=False
)

worst.to_csv(
    OUTPUT_DIR / "worst_images.csv", index=False
)

uncertain.to_csv(
    OUTPUT_DIR / "uncertain_images.csv", index=False
)

low_iou.to_csv(
    OUTPUT_DIR / "low_iou_images.csv", index=False
)

# 4. Load original image and ground truth
def load_comparison(image_name):

    image_path = IMAGE_DIR / image_name

    gt_name = image_name.replace(
        "um_", "um_lane_", 1
    )

    gt_path = GT_DIR / gt_name

    image = cv2.imread(str(image_path))
    gt = cv2.imread(str(gt_path))

    if image is None or gt is None:
        return None, None, None

    if image.shape[:2] != gt.shape[:2]:
        return None, None, None

    valid = gt[:, :, 2] > 0
    actual = (gt[:, :, 0] > 0) & valid

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[actual] = 255

    overlay = image.copy()
    overlay[actual] = (0, 255, 0)

    overlay = cv2.addWeighted(
        image, 0.65, overlay, 0.35, 0
    )

    return image, mask, overlay


# 5. Visual comparison
selected = pd.concat([best, worst], ignore_index=True)

fig, axes = plt.subplots(
    len(selected), 3,
    figsize=(16, 3 * len(selected)),
    squeeze=False,
    constrained_layout=True
)

for i, row in selected.iterrows():

    image_name = row["Image"]
    iou = row["IoU"]

    category = "BEST" if i < len(best) else "WORST"

    image, mask, overlay = load_comparison(image_name)

    if image is None:
        for ax in axes[i]:
            ax.text(
                0.5, 0.5,
                "Image unavailable",
                ha="center", va="center"
            )
            ax.axis("off")
        continue

    axes[i, 0].imshow(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    axes[i, 0].set_title(
        f"{category}: {image_name}\nIoU: {iou:.2f}%"
    )

    axes[i, 1].imshow(
        mask, cmap="gray", vmin=0, vmax=255
    )

    axes[i, 1].set_title("KITTI Ground Truth")

    axes[i, 2].imshow(
        cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    )

    axes[i, 2].set_title("Actual Lane Region")

    for ax in axes[i]:
        ax.axis("off")

fig.suptitle(
    "RoadVision AI - Failure Analysis",
    fontsize=20
)

fig.savefig(
    OUTPUT_DIR / "failure_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

# 6. Performance categories
excellent = int((df["IoU"] >= 80).sum())

moderate = int(
    ((df["IoU"] >= 50) & (df["IoU"] < 80)).sum()
)

poor = int(
    ((df["IoU"] > 0) & (df["IoU"] < 50)).sum()
)

failed = int((df["IoU"] == 0).sum())

categories = [
    "High (80-100%)",
    "Moderate (50-80%)",
    "Low (0-50%)",
    "Failed (0%)"
]

counts = [excellent, moderate, poor, failed]

fig2, ax = plt.subplots(
    figsize=(10, 6),
    constrained_layout=True
)

bars = ax.bar(
    categories,
    counts,
    color=["green", "royalblue", "orange", "red"]
)

ax.bar_label(bars, padding=3)
ax.set_ylim(0, max(counts) * 1.15 + 1)

ax.set_title("RoadVision AI - Performance Categories")
ax.set_ylabel("Number of Images")

fig2.savefig(
    OUTPUT_DIR / "failure_distribution.png",
    dpi=150
)

# 7. Generate summary
report = f"""
========== ROADVISION AI ==========
FAILURE ANALYSIS REPORT

Total evaluated images: {len(df)}
High IoU images: {excellent}
Moderate IoU images: {moderate}
Low IoU images: {poor}
Zero IoU images: {failed}
Uncertain detections: {len(uncertain)}

Average IoU: {df['IoU'].mean():.2f}%

Best performing images:
{best[['Image', 'IoU', 'Status']].to_string(index=False)}

Worst performing images:
{worst[['Image', 'IoU', 'Status']].to_string(index=False)}

Possible failure factors to investigate:
- Curved lane boundaries
- Faded lane markings
- Shadows and poor lighting
- Vehicle occlusion
- Incorrect boundary selection
- Fixed region of interest

Note:
Failure causes require visual verification.
IoU alone cannot establish the exact cause.
"""

(OUTPUT_DIR / "failure_summary.txt").write_text(
    report, encoding="utf-8"
)

print(report)
print("All failure analysis outputs saved successfully")
print("Output folder:", OUTPUT_DIR)

plt.show()
