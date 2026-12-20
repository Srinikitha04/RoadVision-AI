from pathlib import Path
import time
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# ROADVISION AI
# STEP 43 - ADVANCED LIDAR CAMERA PROJECTION
# ==========================================

start = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

CALIB = ROOT / "data/kitti_raw/2011_09_26"

DRIVE = CALIB / "2011_09_26_drive_0005_sync"

PREVIOUS = ROOT / "outputs/coordinate_transformation"

OUTPUT = ROOT / "outputs/advanced_lidar_projection"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. LOAD STEP 42 OUTPUTS
# ==========================================

report = json.loads(
    (PREVIOUS / "transformation_report.json").read_text(
        encoding="utf-8"
    )
)

if not report["validation_passed"]:
    raise ValueError("Coordinate validation failed")

frame_id = Path(report["frame"]).stem

with np.load(
    PREVIOUS / "transformed_points.npz"
) as data:

    lidar_xyz = data["lidar_xyz"]

    camera_xyz = data[
        "rectified_camera2_xyz"
    ]

    intensity = data["intensity"]

if not (
    len(lidar_xyz) ==
    len(camera_xyz) ==
    len(intensity)
):
    raise ValueError("Point count mismatch")

image_path = (
    DRIVE / "image_02/data" /
    f"{frame_id}.png"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Camera image not found")

h, w = image.shape[:2]

# ==========================================
# 2. CAMERA INTRINSIC MATRIX
# ==========================================

calibration = {}

for line in (
    CALIB / "calib_cam_to_cam.txt"
).read_text().splitlines():

    if ":" not in line:
        continue

    key, values = line.split(":", 1)

    try:

        calibration[key.strip()] = np.array([
            float(v)
            for v in values.split()
        ])

    except ValueError:
        continue

P2 = calibration[
    "P_rect_02"
].reshape(3, 4)

K = P2[:, :3]

# ==========================================
# 3. REMOVE POINTS BEHIND CAMERA
# ==========================================

depth = camera_xyz[:, 2]

valid = (
    np.isfinite(camera_xyz).all(axis=1) &
    (depth > 0.1)
)

camera_front = camera_xyz[valid]
lidar_front = lidar_xyz[valid]

intensity_front = intensity[valid]

# ==========================================
# 4. PROJECT INTO IMAGE COORDINATES
# ==========================================

projection = camera_front @ K.T

uv = (
    projection[:, :2] /
    projection[:, 2, None]
)

inside = (
    np.isfinite(uv).all(axis=1) &
    (uv[:, 0] >= 0) &
    (uv[:, 0] < w) &
    (uv[:, 1] >= 0) &
    (uv[:, 1] < h)
)

uv = uv[inside]

camera_visible = camera_front[inside]
lidar_visible = lidar_front[inside]

intensity_visible = intensity_front[inside]

pixels = np.rint(uv).astype(np.int32)

# Remove pixels outside boundary after rounding

inside_pixel = (
    (pixels[:, 0] >= 0) &
    (pixels[:, 0] < w) &
    (pixels[:, 1] >= 0) &
    (pixels[:, 1] < h)
)

pixels = pixels[inside_pixel]

camera_visible = camera_visible[inside_pixel]
lidar_visible = lidar_visible[inside_pixel]

intensity_visible = intensity_visible[
    inside_pixel
]

depth_visible = camera_visible[:, 2]

if len(pixels) == 0:
    raise ValueError("No visible projected points")

# ==========================================
# 5. Z-BUFFER OCCLUSION HANDLING
# ==========================================

pixel_ids = (
    pixels[:, 1].astype(np.int64) * w +
    pixels[:, 0]
)

# Sort by pixel, then nearest depth

order = np.lexsort((
    depth_visible,
    pixel_ids
))

ordered_ids = pixel_ids[order]

_, first_positions = np.unique(
    ordered_ids,
    return_index=True
)

selected = order[first_positions]

final_pixels = pixels[selected]

final_depth = depth_visible[selected]

final_lidar = lidar_visible[selected]

final_camera = camera_visible[selected]

final_intensity = intensity_visible[selected]

removed = (
    len(pixels) - len(final_pixels)
)

# ==========================================
# 6. GENERATE METRIC DEPTH MAP
# ==========================================

depth_map = np.zeros(
    (h, w),
    dtype=np.float32
)

px = final_pixels[:, 0]
py = final_pixels[:, 1]

depth_map[py, px] = final_depth

# Save actual metric depth in meters

np.save(
    OUTPUT / "depth_map_meters.npy",
    depth_map
)

# 16-bit PNG with centimeter units
# Zero represents no LiDAR measurement

depth_16bit = np.clip(
    np.rint(depth_map * 100),
    0,
    65535
).astype(np.uint16)

if not cv2.imwrite(
    str(OUTPUT / "depth_map_16bit.png"),
    depth_16bit
):
    raise IOError("Depth PNG could not be saved")

# ==========================================
# 7. DISTANCE-BASED COLORS
# ==========================================

depth_scale = (
    255 *
    (
        1 - np.clip(
            final_depth / 60.0,
            0, 1
        )
    )
).astype(np.uint8)

depth_colors = cv2.applyColorMap(
    depth_scale.reshape(-1, 1),
    cv2.COLORMAP_TURBO
).reshape(-1, 3)

colored_depth = np.zeros_like(image)

colored_depth[py, px] = depth_colors

# ==========================================
# 8. INTENSITY VISUALIZATION
# ==========================================

low, high = np.percentile(
    final_intensity,
    [2, 98]
)

normalized = np.clip(
    (final_intensity - low) /
    max(float(high - low), 1e-8),
    0, 1
)

intensity_scale = (
    normalized * 255
).astype(np.uint8)

intensity_colors = cv2.applyColorMap(
    intensity_scale.reshape(-1, 1),
    cv2.COLORMAP_VIRIDIS
).reshape(-1, 3)

intensity_map = np.zeros_like(image)

intensity_map[py, px] = intensity_colors

# ==========================================
# 9. CREATE CLEAR CAMERA OVERLAYS
# ==========================================

def create_overlay(colors):

    paint = np.zeros_like(image)

    mask = np.zeros(
        (h, w),
        dtype=np.uint8
    )

    # Far points first, near points last

    draw_order = np.argsort(
        final_depth
    )[::-1]

    for index in draw_order:

        point = tuple(
            map(int, final_pixels[index])
        )

        color = tuple(
            map(int, colors[index])
        )

        cv2.circle(
            paint,
            point,
            1,
            color,
            -1
        )

        cv2.circle(
            mask,
            point,
            1,
            255,
            -1
        )

    blended = cv2.addWeighted(
        image, 0.30,
        paint, 0.70,
        0
    )

    result = image.copy()

    result[mask > 0] = blended[mask > 0]

    return result


depth_overlay = create_overlay(
    depth_colors
)

intensity_overlay = create_overlay(
    intensity_colors
)

elapsed = (
    time.perf_counter() - start
) * 1000

# ==========================================
# 10. SAVE PROJECTED POINT DATA
# ==========================================

np.savez_compressed(
    OUTPUT / "projected_points.npz",
    frame_id=frame_id,
    pixel_uv=final_pixels,
    lidar_xyz=final_lidar,
    camera_xyz=final_camera,
    depth_m=final_depth,
    intensity=final_intensity
)

# ==========================================
# 11. SAVE VISUAL OUTPUTS
# ==========================================

outputs = {
    "original_camera.png": image,
    "depth_overlay.png": depth_overlay,
    "colored_depth_map.png": colored_depth,
    "intensity_map.png": intensity_map,
    "intensity_overlay.png": intensity_overlay
}

for name, output in outputs.items():

    success = cv2.imwrite(
        str(OUTPUT / name),
        output
    )

    if not success:
        raise IOError(f"Could not save {name}")

# ==========================================
# 12. PERFORMANCE REPORT
# ==========================================

coverage = (
    len(final_pixels) / (h * w)
) * 100

summary = {
    "project": "RoadVision AI",
    "step": 43,
    "frame_id": frame_id,
    "image_width": w,
    "image_height": h,
    "total_lidar_points": len(lidar_xyz),
    "front_camera_points": len(camera_front),
    "projected_points_before_zbuffer": len(pixels),
    "duplicate_pixel_points_removed": removed,
    "final_projected_points": len(final_pixels),
    "depth_coverage_percent": round(coverage, 2),
    "minimum_depth_m": float(final_depth.min()),
    "maximum_depth_m": float(final_depth.max()),
    "average_depth_m": float(final_depth.mean()),
    "processing_ms": round(elapsed, 2),
    "depth_png_unit": "centimeters",
    "missing_depth_value": 0,
    "depth_png_saturated_points": int(
        np.count_nonzero(final_depth > 655.35)
    )
}

(OUTPUT / "projection_report.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n========== ROADVISION AI ==========")
print("Step 43 - Advanced LiDAR Projection\n")

for key, value in summary.items():
    print(f"{key}: {value}")

# ==========================================
# 13. PROFESSIONAL DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 9),
    facecolor="#0b111a"
)

panels = [
    (image, "Original Camera"),
    (depth_overlay, "Distance-Colored LiDAR Projection"),
    (colored_depth, "Sparse LiDAR Depth Map"),
    (intensity_overlay, "LiDAR Intensity Overlay")
]

for ax, (img, title) in zip(
    axes.flat,
    panels
):

    ax.imshow(
        cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
    )

    ax.set_title(
        title,
        fontsize=13,
        pad=10
    )

    ax.axis("off")

fig.suptitle(
    "RoadVision AI | Advanced LiDAR Projection",
    fontsize=21,
    fontweight="bold"
)

# Depth color scale

scalar = plt.cm.ScalarMappable(
    cmap="turbo_r",
    norm=plt.Normalize(0, 60)
)

scalar.set_array([])

colorbar = fig.colorbar(
    scalar,
    ax=axes.ravel().tolist(),
    shrink=0.65,
    pad=0.02
)

colorbar.set_label(
    "Camera depth (m), clipped at 60 m"
)

fig.text(
    0.5,
    0.04,
    f"Projected points: {len(final_pixels):,} | "
    f"Duplicates removed: {removed:,} | "
    f"Pixel coverage: {coverage:.2f}% | "
    f"Processing: {elapsed:.2f} ms",
    ha="center",
    fontsize=12,
    color="#70ffb0"
)

fig.subplots_adjust(
    left=0.03,
    right=0.88,
    top=0.90,
    bottom=0.10,
    hspace=0.25,
    wspace=0.08
)

fig.savefig(
    OUTPUT / "projection_dashboard.png",
    dpi=200,
    facecolor=fig.get_facecolor()
)

print("\nAll projection outputs saved.")
print("Output folder:", OUTPUT)

plt.show()
plt.close(fig)

print("\nStep 43 execution finished.")