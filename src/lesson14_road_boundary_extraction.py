import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv
import time

# ==========================================
# ROADVISION AI
# Step 29 - Road Boundary Extraction
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "outputs/road_segmentation"
OUTPUT_DIR = ROOT / "outputs/road_boundaries"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load Step 28 outputs
image = cv2.imread(
    str(INPUT_DIR / "original_road.png")
)

road_mask = cv2.imread(
    str(INPUT_DIR / "road_mask.png"),
    cv2.IMREAD_GRAYSCALE
)

if image is None or road_mask is None:
    raise FileNotFoundError(
        "Step 28 output files not found"
    )

h, w = image.shape[:2]

if road_mask.shape != (h, w):
    raise ValueError("Image and mask size mismatch")

start = time.perf_counter()

# 2. Convert to binary mask
_, road_mask = cv2.threshold(
    road_mask,
    127,
    255,
    cv2.THRESH_BINARY
)

# 3. Refine road mask
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (5, 5)
)

clean_mask = cv2.morphologyEx(
    road_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# 4. Extract road contours
contours, _ = cv2.findContours(
    clean_mask.copy(),
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

contour_image = image.copy()
main_mask = np.zeros_like(clean_mask)

if contours:

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    cv2.drawContours(
        main_mask,
        [largest_contour],
        -1,
        255,
        cv2.FILLED
    )

    cv2.drawContours(
        contour_image,
        [largest_contour],
        -1,
        (0, 255, 255),
        2
    )

# 5. Extract left and right boundaries
left_points = []
right_points = []
center_points = []
geometry = []

for y in range(int(h * 0.45), h, 3):

    xs = np.flatnonzero(
        main_mask[y] > 0
    )

    if len(xs) < 10:
        continue

    left_x = int(xs[0])
    right_x = int(xs[-1])

    width = right_x - left_x

    if width < 10:
        continue

    center_x = int(
        (left_x + right_x) / 2
    )

    left_points.append((left_x, y))
    right_points.append((right_x, y))
    center_points.append((center_x, y))

    geometry.append([
        y,
        left_x,
        right_x,
        center_x,
        width
    ])

# 6. Boundary visualization
boundary_image = image.copy()
boundary_mask = np.zeros_like(image)

def draw_boundary(points, color):

    if len(points) < 2:
        return

    pts = np.array(
        points,
        dtype=np.int32
    ).reshape(-1, 1, 2)

    cv2.polylines(
        boundary_image,
        [pts],
        False,
        color,
        3
    )

    cv2.polylines(
        boundary_mask,
        [pts],
        False,
        color,
        3
    )

# Blue: Left boundary
draw_boundary(
    left_points,
    (255, 0, 0)
)

# Red: Right boundary
draw_boundary(
    right_points,
    (0, 0, 255)
)

# Yellow: Estimated road center
draw_boundary(
    center_points,
    (0, 255, 255)
)

# 7. Combined road visualization
overlay = image.copy()

overlay[main_mask > 0] = (
    0, 255, 0
)

combined = cv2.addWeighted(
    image,
    0.70,
    overlay,
    0.30,
    0
)

line_pixels = np.any(
    boundary_mask > 0,
    axis=2
)

combined[line_pixels] = (
    boundary_mask[line_pixels]
)

# 8. Calculate geometry statistics
widths = [
    row[4] for row in geometry
]

average_width = (
    float(np.mean(widths))
    if widths else 0.0
)

maximum_width = (
    max(widths)
    if widths else 0
)

minimum_width = (
    min(widths)
    if widths else 0
)

status = (
    "Road boundaries estimated"
    if len(geometry) >= 2
    else "Road boundaries uncertain"
)

elapsed = (
    time.perf_counter() - start
) * 1000

# 9. Save boundary coordinates
csv_path = (
    OUTPUT_DIR / "road_geometry.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Y",
        "Left_X",
        "Right_X",
        "Center_X",
        "Road_Width_Pixels"
    ])

    writer.writerows(geometry)

# 10. Save images
outputs = {
    "refined_road_mask.png": main_mask,
    "road_contour.png": contour_image,
    "road_boundary_mask.png": boundary_mask,
    "road_boundaries.png": boundary_image,
    "combined_road_geometry.png": combined
}

for name, output in outputs.items():

    if not cv2.imwrite(
        str(OUTPUT_DIR / name),
        output
    ):
        raise IOError(
            f"Unable to save {name}"
        )

# 11. Performance report
summary = f"""
========== ROADVISION AI ==========
Step 29 - Road Boundary Extraction

Source: Step 28 Road Segmentation
Image resolution: {w} x {h}
Status: {status}

Left boundary points: {len(left_points)}
Right boundary points: {len(right_points)}
Centerline points: {len(center_points)}

Average road width: {average_width:.2f} pixels
Maximum road width: {maximum_width} pixels
Minimum road width: {minimum_width} pixels

Processing time: {elapsed:.2f} ms

Boundaries are derived from the predicted mask.
Widths are image pixels, not physical meters.
Centerline is an image-based estimate.
Ground truth evaluation is pending.
Research prototype only.

All outputs saved successfully.
Output folder: {OUTPUT_DIR}
"""

print(summary)

(OUTPUT_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

# 12. Visualization dashboard
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 8)
)

panels = [
    (image, "Original Road"),
    (main_mask, "Refined Road Mask"),
    (contour_image, "Road Contour"),
    (boundary_image, "Estimated Road Boundaries"),
    (combined, "Combined Road Geometry")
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

# Road width profile
ax = axes[1, 2]

if geometry:

    y_values = [
        row[0] for row in geometry
    ]

    ax.plot(
        y_values,
        widths,
        color="royalblue",
        linewidth=2
    )

    ax.axhline(
        average_width,
        color="red",
        linestyle="--",
        label=f"Mean: {average_width:.1f} px"
    )

    ax.legend()

else:

    ax.text(
        0.5,
        0.5,
        "No valid boundary points",
        ha="center",
        transform=ax.transAxes
    )

ax.set_title("Road Width Profile")
ax.set_xlabel("Image Y Coordinate")
ax.set_ylabel("Road Width (Pixels)")
ax.grid(alpha=0.3)

fig.suptitle(
    "RoadVision AI - Road Boundary Extraction",
    fontsize=18
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)

plt.savefig(
    OUTPUT_DIR / "boundary_dashboard.png",
    dpi=150
)

plt.show()