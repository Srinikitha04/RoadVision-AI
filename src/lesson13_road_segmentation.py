import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# ROADVISION AI
# Step 28 - Road Region Segmentation
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
OUTPUT_DIR = ROOT / "outputs/road_segmentation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load road image
image_path = IMAGE_DIR / "um_000000.png"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

h, w = image.shape[:2]

start = time.perf_counter()

# 2. Initialize GrabCut mask
mask = np.full(
    (h, w),
    cv2.GC_PR_BGD,
    dtype=np.uint8
)

# Upper image region as background
mask[:int(h * 0.45), :] = cv2.GC_BGD

# 3. Define probable road region
road_polygon = np.array([[
    (int(w * 0.05), h - 1),
    (int(w * 0.42), int(h * 0.53)),
    (int(w * 0.58), int(h * 0.53)),
    (int(w * 0.95), h - 1)
]], dtype=np.int32)

cv2.fillPoly(
    mask,
    road_polygon,
    cv2.GC_PR_FGD
)

# 4. Define foreground seed
foreground_polygon = np.array([[
    (int(w * 0.40), int(h * 0.95)),
    (int(w * 0.47), int(h * 0.78)),
    (int(w * 0.53), int(h * 0.78)),
    (int(w * 0.60), int(h * 0.95))
]], dtype=np.int32)

cv2.fillPoly(
    mask,
    foreground_polygon,
    cv2.GC_FGD
)

# Save initialization visualization
seed_visual = np.zeros_like(image)

seed_visual[mask == cv2.GC_BGD] = (0, 0, 0)
seed_visual[mask == cv2.GC_PR_BGD] = (80, 80, 80)
seed_visual[mask == cv2.GC_PR_FGD] = (0, 255, 255)
seed_visual[mask == cv2.GC_FGD] = (0, 255, 0)

# 5. Initialize GrabCut models
background_model = np.zeros(
    (1, 65),
    dtype=np.float64
)

foreground_model = np.zeros(
    (1, 65),
    dtype=np.float64
)

# 6. Apply GrabCut segmentation
cv2.grabCut(
    image,
    mask,
    None,
    background_model,
    foreground_model,
    5,
    cv2.GC_INIT_WITH_MASK
)

# 7. Generate binary road mask
road_mask = np.where(
    (mask == cv2.GC_FGD) |
    (mask == cv2.GC_PR_FGD),
    255,
    0
).astype(np.uint8)

# 8. Morphological refinement
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (7, 7)
)

road_mask = cv2.morphologyEx(
    road_mask,
    cv2.MORPH_CLOSE,
    kernel
)

road_mask = cv2.morphologyEx(
    road_mask,
    cv2.MORPH_OPEN,
    kernel
)

# 9. Keep largest connected region
num_labels, labels, stats, _ = (
    cv2.connectedComponentsWithStats(
        road_mask,
        connectivity=8
    )
)

if num_labels > 1:

    largest_label = (
        1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )
    )

    road_mask = np.where(
        labels == largest_label,
        255,
        0
    ).astype(np.uint8)

# 10. Extract estimated road surface
segmented_road = cv2.bitwise_and(
    image,
    image,
    mask=road_mask
)

# 11. Generate road overlay
overlay = image.copy()

overlay[road_mask > 0] = (0, 255, 0)

result = cv2.addWeighted(
    image,
    0.65,
    overlay,
    0.35,
    0
)

# 12. Calculate image coverage
road_pixels = np.count_nonzero(road_mask)

total_pixels = h * w

coverage = (
    road_pixels / total_pixels
) * 100

elapsed = (
    time.perf_counter() - start
) * 1000

status = (
    "Road region estimated"
    if road_pixels > 0
    else "Road region uncertain"
)

cv2.putText(
    result,
    f"Road Coverage: {coverage:.2f}%",
    (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (0, 255, 0),
    2
)

# 13. Save outputs
outputs = {
    "original_road.png": image,
    "segmentation_seeds.png": seed_visual,
    "road_mask.png": road_mask,
    "segmented_road.png": segmented_road,
    "road_segmentation_overlay.png": result
}

for name, output in outputs.items():

    if not cv2.imwrite(
        str(OUTPUT_DIR / name),
        output
    ):
        raise IOError(
            f"Unable to save {name}"
        )

# 14. Performance report
summary = f"""
========== ROADVISION AI ==========
Step 28 - Road Region Segmentation

Image: {image_path.name}
Resolution: {w} x {h}
Algorithm: GrabCut
Status: {status}

Total image pixels: {total_pixels}
Estimated road pixels: {road_pixels}
Road image coverage: {coverage:.2f}%
Processing time: {elapsed:.2f} ms

Road coverage is not accuracy.
Ground truth evaluation is pending.
Research prototype only.

All image outputs saved successfully.
Output folder: {OUTPUT_DIR}
"""

print(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

# 15. Visualization
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 8)
)

panels = [
    (image, "Original Road"),
    (seed_visual, "GrabCut Initialization"),
    (road_mask, "Estimated Road Mask"),
    (segmented_road, "Extracted Road Surface"),
    (result, "Road Segmentation Overlay")
]

for ax, (img, title) in zip(
    axes.flat,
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

# Road coverage chart
axes[1, 2].pie(
    [coverage, 100 - coverage],
    labels=[
        "Estimated Road",
        "Remaining Region"
    ],
    colors=[
        "seagreen",
        "lightgray"
    ],
    autopct="%1.1f%%",
    startangle=90
)

axes[1, 2].set_title(
    "Estimated Road Image Coverage"
)

fig.suptitle(
    "RoadVision AI - Road Region Segmentation",
    fontsize=18
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)

plt.savefig(
    OUTPUT_DIR / "segmentation_dashboard.png",
    dpi=150
)

plt.show()