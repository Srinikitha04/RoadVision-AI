import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# ROADVISION AI
# Step 30 - Drivable Area Visualization
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEG_DIR = ROOT / "outputs/road_segmentation"
BOUNDARY_DIR = ROOT / "outputs/road_boundaries"
INTEGRATED_DIR = ROOT / "outputs/integrated_perception"

OUTPUT_DIR = ROOT / "outputs/drivable_area"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load original image
image = cv2.imread(
    str(SEG_DIR / "original_road.png")
)

road_mask = cv2.imread(
    str(BOUNDARY_DIR / "refined_road_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

lane_mask = cv2.imread(
    str(INTEGRATED_DIR / "lane_region.png"),
    cv2.IMREAD_GRAYSCALE
)

object_image = cv2.imread(
    str(INTEGRATED_DIR / "object_region_mask.png")
)

integrated_original = cv2.imread(
    str(INTEGRATED_DIR / "original_road.png")
)

if any(x is None for x in [
    image,
    road_mask,
    lane_mask,
    object_image,
    integrated_original
]):
    raise FileNotFoundError(
        "Required previous step outputs are missing."
    )

h, w = image.shape[:2]

if not np.array_equal(image, integrated_original):
    raise ValueError(
        "Previous outputs belong to different images."
    )

for mask in [road_mask, lane_mask, object_image]:
    if mask.shape[:2] != (h, w):
        raise ValueError("Mask resolution mismatch.")

start = time.perf_counter()

# 2. Prepare binary masks
road_mask = np.where(
    road_mask > 127, 255, 0
).astype(np.uint8)

lane_mask = np.where(
    lane_mask > 127, 255, 0
).astype(np.uint8)

object_mask = np.where(
    np.any(object_image > 0, axis=2),
    255,
    0
).astype(np.uint8)

# 3. Estimated lane within road region
road_lane_mask = cv2.bitwise_and(
    road_mask,
    lane_mask
)

# 4. Detected object overlap with road
road_object_overlap = cv2.bitwise_and(
    road_mask,
    object_mask
)

# 5. Estimated lane excluding object boxes
candidate_mask = cv2.bitwise_and(
    road_lane_mask,
    cv2.bitwise_not(object_mask)
)

# 6. Calculate pixel statistics
total_pixels = h * w

road_pixels = cv2.countNonZero(road_mask)

lane_pixels = cv2.countNonZero(
    road_lane_mask
)

overlap_pixels = cv2.countNonZero(
    road_object_overlap
)

candidate_pixels = cv2.countNonZero(
    candidate_mask
)

road_coverage = (
    road_pixels / total_pixels
) * 100

lane_coverage = (
    lane_pixels / total_pixels
) * 100

candidate_coverage = (
    candidate_pixels / total_pixels
) * 100

object_overlap_percent = (
    overlap_pixels / road_pixels * 100
    if road_pixels else 0
)

# 7. Create colored visualization
overlay = image.copy()

# Green: Estimated road
overlay[road_mask > 0] = (0, 255, 0)

# Blue: Estimated lane
overlay[road_lane_mask > 0] = (255, 0, 0)

# Yellow: Candidate region
overlay[candidate_mask > 0] = (0, 255, 255)

# Red: Detected object boxes
overlay[object_mask > 0] = (0, 0, 255)

final_image = cv2.addWeighted(
    image,
    0.60,
    overlay,
    0.40,
    0
)

# 8. Extract candidate region
candidate_region = cv2.bitwise_and(
    image,
    image,
    mask=candidate_mask
)

elapsed = (
    time.perf_counter() - start
) * 1000

# 9. Save outputs
outputs = {
    "original_road.png": image,
    "road_mask.png": road_mask,
    "lane_within_road.png": road_lane_mask,
    "object_mask.png": object_mask,
    "road_object_overlap.png": road_object_overlap,
    "candidate_area_mask.png": candidate_mask,
    "candidate_area.png": candidate_region,
    "drivable_area_overlay.png": final_image
}

for name, output in outputs.items():

    if not cv2.imwrite(
        str(OUTPUT_DIR / name),
        output
    ):
        raise IOError(f"Unable to save {name}")

# 10. Generate summary
status = (
    "Candidate region estimated"
    if candidate_pixels > 0
    else "No candidate region estimated"
)

summary = f"""
========== ROADVISION AI ==========
Step 30 - Drivable Area Visualization

Resolution: {w} x {h}
Status: {status}

Total image pixels: {total_pixels}
Estimated road pixels: {road_pixels}
Lane within road pixels: {lane_pixels}
Road-object overlap pixels: {overlap_pixels}
Candidate area pixels: {candidate_pixels}

Road image coverage: {road_coverage:.2f}%
Lane image coverage: {lane_coverage:.2f}%
Candidate image coverage: {candidate_coverage:.2f}%
Object overlap within road: {object_overlap_percent:.2f}%

Processing time: {elapsed:.2f} ms

Candidate area is a 2D image-based estimate.
Object boxes are not exact obstacle shapes.
Undetected objects may still be present.
Coverage is not accuracy.
Not suitable for actual driving decisions.
Research prototype only.

Output folder: {OUTPUT_DIR}
"""

print(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

# 11. Visualization dashboard
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 8)
)

panels = [
    (image, "Original Road"),
    (road_mask, "Estimated Road Mask"),
    (road_lane_mask, "Lane Within Road"),
    (object_mask, "Detected Object Regions"),
    (candidate_mask, "Candidate Area Mask"),
    (final_image, "Combined Drivable Area Estimate")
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

fig.suptitle(
    "RoadVision AI - Drivable Area Visualization",
    fontsize=18
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)

plt.savefig(
    OUTPUT_DIR / "drivable_area_dashboard.png",
    dpi=150
)

print("All outputs saved successfully.")

plt.show()