from pathlib import Path
from collections import Counter
import csv
import json
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# ROADVISION AI
# STEP 45 - OBJECT DISTANCE ESTIMATION
# ==========================================

start = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

PREVIOUS = ROOT / "outputs/yolo_lidar_association"

PROJECTION = ROOT / "outputs/advanced_lidar_projection"

OUTPUT = ROOT / "outputs/object_distance_estimation"

OUTPUT.mkdir(parents=True, exist_ok=True)

MIN_POINTS = 6
MIN_YOLO_CONFIDENCE = 0.50

# ==========================================
# 1. LOAD PREVIOUS OBJECT ASSOCIATIONS
# ==========================================

with (
    PREVIOUS / "object_associations.csv"
).open(
    "r",
    encoding="utf-8"
) as file:

    objects = list(csv.DictReader(file))

with np.load(
    PREVIOUS / "object_point_associations.npz"
) as data:

    frame_id = str(data["frame_id"].item())

    object_ids = data["object_ids"]
    point_indices = data["point_indices"]

    lidar_xyz = data["lidar_xyz"]
    camera_xyz = data["camera_xyz"]

    pixels = data["pixel_uv"]

if not (
    len(object_ids) ==
    len(point_indices) ==
    len(lidar_xyz) ==
    len(camera_xyz) ==
    len(pixels)
):
    raise ValueError("Associated point data mismatch")

if any(
    row["frame_id"] != frame_id
    for row in objects
):
    raise ValueError("Object frame mismatch")

image = cv2.imread(
    str(PROJECTION / "original_camera.png")
)

if image is None:
    raise FileNotFoundError("Camera image missing")

h, w = image.shape[:2]

result = image.copy()

# ==========================================
# 2. IDENTIFY SHARED LIDAR POINTS
# ==========================================

_, inverse, counts = np.unique(
    point_indices,
    return_inverse=True,
    return_counts=True
)

shared_mask = counts[inverse] > 1

# ==========================================
# 3. DISTANCE ESTIMATION FUNCTION
# ==========================================

def estimate_distance(row):

    object_id = int(row["object_id"])

    matches = np.flatnonzero(
        object_ids == object_id
    )

    if len(matches) != int(
        row["associated_points"]
    ):
        raise ValueError(
            f"Point count mismatch for ID {object_id}"
        )

    # Exclude points associated
    # with multiple detections

    unique_matches = matches[
        ~shared_mask[matches]
    ]

    valid = (
        np.isfinite(
            lidar_xyz[unique_matches]
        ).all(axis=1) &
        np.isfinite(
            camera_xyz[unique_matches]
        ).all(axis=1)
    )

    unique_matches = unique_matches[valid]

    if len(unique_matches) < MIN_POINTS:

        return None, np.empty(0, dtype=int)

    points = lidar_xyz[unique_matches]

    # Euclidean range from LiDAR sensor

    ranges = np.linalg.norm(
        points,
        axis=1
    )

    positive = ranges > 0.1

    unique_matches = unique_matches[positive]
    ranges = ranges[positive]

    if len(ranges) < MIN_POINTS:

        return None, np.empty(0, dtype=int)

    # Median Absolute Deviation
    # Robust outlier filtering

    initial_median = np.median(ranges)

    mad = np.median(
        np.abs(ranges - initial_median)
    )

    tolerance = max(
        0.25,
        3.0 * 1.4826 * mad
    )

    inliers = (
        np.abs(ranges - initial_median)
        <= tolerance
    )

    selected = unique_matches[inliers]

    if len(selected) < MIN_POINTS:

        return None, np.empty(0, dtype=int)

    clean_points = lidar_xyz[selected]

    clean_ranges = np.linalg.norm(
        clean_points,
        axis=1
    )

    planar_ranges = np.linalg.norm(
        clean_points[:, :2],
        axis=1
    )

    median_range = float(
        np.median(clean_ranges)
    )

    p10, p25, p75, p90 = np.percentile(
        clean_ranges,
        [10, 25, 75, 90]
    )

    spread = float(p75 - p25)

    center = np.median(
        clean_points,
        axis=0
    )

    camera_depth = float(
        np.median(
            camera_xyz[selected, 2]
        )
    )

    confidence = float(
        row["yolo_confidence"]
    )

    status = "provisional_estimate"

    if (
        row["association_status"] ==
        "lidar_candidate" and

        confidence >= MIN_YOLO_CONFIDENCE and

        len(selected) >= 10 and

        spread <= max(
            1.0, 0.15 * median_range
        )
    ):

        status = "supported_estimate"

    estimate = {
        "distance_m": median_range,
        "minimum_range_m": float(
            clean_ranges.min()
        ),
        "maximum_range_m": float(
            clean_ranges.max()
        ),
        "range_p10_m": float(p10),
        "range_p90_m": float(p90),
        "range_iqr_m": spread,
        "horizontal_range_m": float(
            np.median(planar_ranges)
        ),
        "camera_depth_m": camera_depth,
        "center_x_m": float(center[0]),
        "center_y_m": float(center[1]),
        "center_z_m": float(center[2]),
        "retained_points": len(selected),
        "removed_outliers": (
            len(ranges) - len(selected)
        ),
        "distance_status": status
    }

    return estimate, selected


# ==========================================
# 4. ESTIMATE ALL OBJECT DISTANCES
# ==========================================

records = []
retained = {}

for row in objects:

    object_id = int(row["object_id"])

    estimate, selected = estimate_distance(
        row
    )

    record = {
        "frame_id": frame_id,
        "object_id": object_id,
        "class": row["class"],
        "yolo_confidence": float(
            row["yolo_confidence"]
        ),
        "association_status": row[
            "association_status"
        ],
        "associated_points": int(
            row["associated_points"]
        ),
        "shared_points_excluded": int(
            row["shared_points"]
        )
    }

    if estimate is None:

        record["distance_m"] = None
        record["retained_points"] = 0

        record["distance_status"] = (
            "unavailable"
        )

    else:

        record.update(estimate)

        retained[object_id] = selected

    records.append(record)

    distance_text = (
        f"{record['distance_m']:.2f} m"
        if record["distance_m"] is not None
        else "Unavailable"
    )

    print(
        f"ID {object_id:02d} | "
        f"{row['class']:15s} | "
        f"Range: {distance_text:15s} | "
        f"{record['distance_status']}"
    )

# ==========================================
# 5. STATUS COLORS
# ==========================================

BGR_COLORS = {
    "supported_estimate": (80, 255, 160),
    "provisional_estimate": (0, 165, 255),
    "unavailable": (170, 170, 170)
}

PLOT_COLORS = {
    "supported_estimate": "#50ffa0",
    "provisional_estimate": "#ffa94d",
    "unavailable": "#aaaaaa"
}

# ==========================================
# 6. DRAW OBJECT DISTANCE OVERLAY
# ==========================================

occupied_labels = []

for row, record in zip(
    objects,
    records
):

    x1 = int(row["x1"])
    y1 = int(row["y1"])
    x2 = int(row["x2"])
    y2 = int(row["y2"])

    status = record["distance_status"]

    color = BGR_COLORS[status]

    object_id = record["object_id"]

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    if record["distance_m"] is None:

        text = f"ID{object_id:02d} N/A"

    else:

        text = (
            f"ID{object_id:02d} "
            f"~{record['distance_m']:.1f}m"
        )

        if status == "provisional_estimate":
            text += "?"

    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), _ = cv2.getTextSize(
        text,
        font,
        0.48,
        1
    )

    lx = max(
        0,
        min(x1, w - tw - 10)
    )

    possible_y = [
        y1 - 5,
        y2 + th + 8,
        y1 + th + 8,
        y1 - th - 12
    ]

    for ly in possible_y:

        ly = max(
            th + 8,
            min(ly, h - 5)
        )

        rect = (
            lx,
            ly - th - 6,
            lx + tw + 8,
            ly + 4
        )

        overlap = any(
            rect[0] < r[2] and
            rect[2] > r[0] and
            rect[1] < r[3] and
            rect[3] > r[1]
            for r in occupied_labels
        )

        if overlap:
            continue

        occupied_labels.append(rect)

        cv2.rectangle(
            result,
            (rect[0], rect[1]),
            (rect[2], rect[3]),
            (15, 20, 30),
            -1
        )

        cv2.putText(
            result,
            text,
            (lx + 4, ly),
            font,
            0.48,
            color,
            1,
            cv2.LINE_AA
        )

        break

# ==========================================
# 7. SAVE CSV AND POINT DATA
# ==========================================

fields = [
    "frame_id",
    "object_id",
    "class",
    "yolo_confidence",
    "association_status",
    "associated_points",
    "shared_points_excluded",
    "distance_m",
    "minimum_range_m",
    "maximum_range_m",
    "range_p10_m",
    "range_p90_m",
    "range_iqr_m",
    "horizontal_range_m",
    "camera_depth_m",
    "center_x_m",
    "center_y_m",
    "center_z_m",
    "retained_points",
    "removed_outliers",
    "distance_status"
]

with (
    OUTPUT / "distance_estimates.csv"
).open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()

    writer.writerows(records)

all_retained = []

for selected in retained.values():

    all_retained.extend(
        selected.tolist()
    )

all_retained = np.asarray(
    all_retained,
    dtype=int
)

np.savez_compressed(
    OUTPUT / "distance_points.npz",
    frame_id=frame_id,
    object_ids=object_ids[all_retained],
    lidar_xyz=lidar_xyz[all_retained],
    camera_xyz=camera_xyz[all_retained],
    pixel_uv=pixels[all_retained]
)

if not cv2.imwrite(
    str(OUTPUT / "distance_overlay.png"),
    result
):
    raise IOError("Distance overlay save failed")

# ==========================================
# 8. SUMMARY REPORT
# ==========================================

status_counts = Counter(
    row["distance_status"]
    for row in records
)

supported = [
    row for row in records
    if row["distance_status"] ==
    "supported_estimate"
]

nearest = min(
    supported,
    key=lambda row: row["distance_m"],
    default=None
)

summary = {
    "project": "RoadVision AI",
    "step": 45,
    "frame_id": frame_id,
    "total_detections": len(records),
    "supported_estimates": status_counts[
        "supported_estimate"
    ],
    "provisional_estimates": status_counts[
        "provisional_estimate"
    ],
    "unavailable_estimates": status_counts[
        "unavailable"
    ],
    "shared_point_memberships_excluded": int(
        np.count_nonzero(shared_mask)
    ),
    "nearest_supported_object": (
        nearest["class"] if nearest else None
    ),
    "nearest_supported_object_id": (
        nearest["object_id"] if nearest else None
    ),
    "nearest_supported_range_m": (
        nearest["distance_m"]
        if nearest else None
    ),
    "processing_ms": round(
        (time.perf_counter() - start) * 1000,
        2
    ),
    "distance_definition": (
        "Median Euclidean range of selected "
        "LiDAR returns relative to sensor"
    ),
    "validation": (
        "Heuristic support, not ground truth"
    ),
    "objects": records
}

(OUTPUT / "distance_report.json").write_text(
    json.dumps(
        summary,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== DISTANCE SUMMARY ==========")

for key, value in summary.items():

    if key != "objects":
        print(f"{key}: {value}")

# ==========================================
# 9. LOAD BEV BACKGROUND
# ==========================================

with np.load(
    PROJECTION / "projected_points.npz"
) as data:

    background = data["lidar_xyz"]

    background_frame = str(
        data["frame_id"].item()
    )

if background_frame != frame_id:

    raise ValueError("BEV frame mismatch")

# ==========================================
# 10. PROFESSIONAL DISTANCE DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(17, 10),
    facecolor="#0b111a",
    layout="constrained"
)

grid = fig.add_gridspec(
    2,
    2,
    height_ratios=[1, 1.3]
)

ax1 = fig.add_subplot(grid[0, :])
ax2 = fig.add_subplot(grid[1, 0])
ax3 = fig.add_subplot(grid[1, 1])

fig.suptitle(
    "RoadVision AI | Object Distance Estimation",
    fontsize=20,
    fontweight="bold"
)

# Camera distance visualization

ax1.imshow(
    cv2.cvtColor(
        result,
        cv2.COLOR_BGR2RGB
    )
)

ax1.set_title(
    "Camera View | Estimated LiDAR Ranges"
)

ax1.axis("off")

# Bird's-eye view

ax2.set_facecolor("#111c29")

ax2.scatter(
    -background[:, 1],
    background[:, 0],
    c="#566575",
    s=0.7,
    alpha=0.45
)

for record in records:

    object_id = record["object_id"]

    if object_id not in retained:
        continue

    points = lidar_xyz[
        retained[object_id]
    ]

    color = PLOT_COLORS[
        record["distance_status"]
    ]

    ax2.scatter(
        -points[:, 1],
        points[:, 0],
        c=color,
        s=5
    )

    ax2.scatter(
        -record["center_y_m"],
        record["center_x_m"],
        c=color,
        s=25
    )

    ax2.annotate(
        f"ID{object_id:02d}",
        (
            -record["center_y_m"],
            record["center_x_m"]
        ),
        color=color,
        fontsize=8
    )

ax2.scatter(
    0, 0,
    c="white",
    marker="+",
    s=90,
    label="LiDAR sensor"
)

ax2.set_title(
    "Bird's-eye View | Associated Objects"
)

ax2.set_xlabel("Right / Left position (m)")
ax2.set_ylabel("Forward position (m)")

ax2.set_xlim(-25, 25)
ax2.set_ylim(0, 75)

ax2.set_aspect("equal")
ax2.grid(alpha=0.15)

ax2.legend(
    loc="upper right",
    fontsize=8
)

# Distance comparison

ax3.set_facecolor("#111c29")

estimated = sorted(
    [
        row for row in records
        if row["distance_m"] is not None
    ],
    key=lambda row: row["distance_m"]
)

if estimated:

    labels = [
        f"ID{row['object_id']:02d} {row['class']}"
        for row in estimated
    ]

    distances = [
        row["distance_m"]
        for row in estimated
    ]

    colors = [
        PLOT_COLORS[row["distance_status"]]
        for row in estimated
    ]

    error_low = [
        max(
            0,
            row["distance_m"] -
            row["range_p10_m"]
        )
        for row in estimated
    ]

    error_high = [
        max(
            0,
            row["range_p90_m"] -
            row["distance_m"]
        )
        for row in estimated
    ]

    ax3.barh(
        labels,
        distances,
        color=colors,
        xerr=[error_low, error_high],
        capsize=3
    )

    ax3.invert_yaxis()

    ax3.set_xlabel(
        "Median LiDAR range (m)"
    )

    ax3.grid(
        axis="x",
        alpha=0.15
    )

else:

    ax3.text(
        0.5, 0.5,
        "No usable distance estimates",
        transform=ax3.transAxes,
        ha="center",
        va="center"
    )

ax3.set_title(
    "Object Range Comparison | P10-P90 Spread"
)

fig.supxlabel(
    "Green: Supported estimate | "
    "Orange: Provisional estimate | "
    "Gray: Unavailable\n"
    "Research prototype - Not validated for driving decisions",
    fontsize=11
)

fig.savefig(
    OUTPUT / "distance_dashboard.png",
    dpi=200,
    facecolor=fig.get_facecolor()
)

print("\nOutputs saved:", OUTPUT)

plt.show()
plt.close(fig)

print("\nStep 45 execution finished.")