from pathlib import Path
from collections import Counter
import csv
import json
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ==========================================
# ROADVISION AI
# STEP 44 - YOLO LIDAR OBJECT ASSOCIATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PREVIOUS = ROOT / "outputs/advanced_lidar_projection"

OUTPUT = ROOT / "outputs/yolo_lidar_association"

OUTPUT.mkdir(parents=True, exist_ok=True)

MIN_POINTS = 4

# ==========================================
# 1. LOAD STEP 43 OUTPUTS
# ==========================================

with np.load(
    PREVIOUS / "projected_points.npz"
) as data:

    frame_id = str(data["frame_id"].item())

    pixels = data["pixel_uv"]
    lidar_xyz = data["lidar_xyz"]
    camera_xyz = data["camera_xyz"]
    depth = data["depth_m"]
    intensity = data["intensity"]

if not (
    len(pixels) ==
    len(lidar_xyz) ==
    len(camera_xyz) ==
    len(depth) ==
    len(intensity)
):
    raise ValueError("Projected point data mismatch")

image = cv2.imread(
    str(PREVIOUS / "original_camera.png")
)

if image is None:
    raise FileNotFoundError("Step 43 image missing")

h, w = image.shape[:2]

previous_report = json.loads(
    (PREVIOUS / "projection_report.json").read_text(
        encoding="utf-8"
    )
)

if (
    previous_report["frame_id"] != frame_id or
    previous_report["image_width"] != w or
    previous_report["image_height"] != h
):
    raise ValueError("Step 43 frame mismatch")

# ==========================================
# 2. LOAD EXISTING YOLO MODEL
# ==========================================

model_paths = sorted(
    ROOT.rglob("yolov8n.pt")
)

if model_paths:

    model_path = str(model_paths[0])

else:

    model_path = "yolov8n.pt"

print("Loading YOLO model:", model_path)

model = YOLO(model_path)

# ==========================================
# 3. ROAD OBJECT CLASSES
# ==========================================

CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign"
}

COLORS = {
    "person": (0, 165, 255),
    "bicycle": (255, 200, 0),
    "car": (0, 255, 0),
    "motorcycle": (255, 0, 255),
    "bus": (0, 255, 255),
    "truck": (255, 100, 50),
    "traffic light": (80, 80, 255),
    "stop sign": (0, 0, 255)
}

# ==========================================
# 4. YOLO OBJECT DETECTION
# ==========================================

start = time.perf_counter()

inference_start = time.perf_counter()

prediction = model.predict(
    source=image,
    conf=0.25,
    imgsz=640,
    device="cpu",
    verbose=False
)[0]

inference_ms = (
    time.perf_counter() - inference_start
) * 1000

detections = []

if prediction.boxes is not None:

    for box in prediction.boxes:

        class_id = int(box.cls.item())

        name = prediction.names[class_id]

        if name not in CLASSES:
            continue

        confidence = float(box.conf.item())

        coordinates = (
            box.xyxy.cpu().numpy()[0]
        )

        x1, y1, x2, y2 = coordinates

        x1 = max(0, int(np.floor(x1)))
        y1 = max(0, int(np.floor(y1)))

        x2 = min(w - 1, int(np.ceil(x2)))
        y2 = min(h - 1, int(np.ceil(y2)))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "object_id": len(detections) + 1,
            "class": name,
            "confidence": confidence,
            "box": (x1, y1, x2, y2)
        })

print("Road objects detected:", len(detections))

# ==========================================
# 5. OBJECT POINT ASSOCIATION
# ==========================================

def associate_points(detection):

    x1, y1, x2, y2 = detection["box"]

    bw = x2 - x1
    bh = y2 - y1

    u = pixels[:, 0]
    v = pixels[:, 1]

    inside = (
        (u >= x1) &
        (u <= x2) &
        (v >= y1) &
        (v <= y2)
    )

    all_candidates = np.flatnonzero(
        inside
    )

    # Inset box reduces background
    # and road points near the edges

    core = (
        inside &
        (u >= x1 + 0.10 * bw) &
        (u <= x2 - 0.10 * bw) &
        (v >= y1 + 0.08 * bh) &
        (v <= y2 - 0.12 * bh)
    )

    candidates = np.flatnonzero(core)

    fallback = False

    if len(candidates) < MIN_POINTS:

        candidates = all_candidates

        fallback = True

    if len(candidates) < MIN_POINTS:

        return (
            np.empty(0, dtype=int),
            len(all_candidates),
            "camera_only"
        )

    # Sort points according to depth

    sorted_indices = candidates[
        np.argsort(depth[candidates])
    ]

    sorted_depth = depth[sorted_indices]

    # Adaptive separation of depth groups

    gaps = np.diff(sorted_depth)

    thresholds = np.clip(
        0.45 + 0.025 * sorted_depth[:-1],
        0.45,
        1.25
    )

    split_positions = (
        np.flatnonzero(
            gaps > thresholds
        ) + 1
    )

    groups = np.split(
        sorted_indices,
        split_positions
    )

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    scored = []

    for group in groups:

        if len(group) < MIN_POINTS:
            continue

        gx = (
            pixels[group, 0] - center_x
        ) / max(bw / 2, 1)

        gy = (
            pixels[group, 1] - center_y
        ) / max(bh / 2, 1)

        centrality = np.exp(
            -(gx ** 2 + gy ** 2)
        )

        median_depth = float(
            np.median(depth[group])
        )

        score = (
            np.sqrt(len(group)) *
            float(np.mean(centrality)) /
            (1 + median_depth / 50)
        )

        scored.append(
            (score, group)
        )

    if not scored:

        return (
            np.empty(0, dtype=int),
            len(all_candidates),
            "camera_only"
        )

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected = scored[0][1]

    status = "lidar_candidate"

    # Ambiguity handling

    if fallback or len(selected) < 6:

        status = "uncertain"

    if len(scored) > 1:

        best_score = scored[0][0]

        second_score = scored[1][0]

        if second_score >= 0.85 * best_score:

            status = "uncertain"

    depth_spread = float(
        np.ptp(depth[selected])
    )

    if depth_spread > 4.0:

        status = "uncertain"

    return (
        selected,
        len(all_candidates),
        status
    )


# ==========================================
# 6. ASSOCIATE ALL DETECTED OBJECTS
# ==========================================

associations = []

point_usage = np.zeros(
    len(pixels),
    dtype=np.int32
)

for detection in detections:

    selected, candidate_count, status = (
        associate_points(detection)
    )

    np.add.at(
        point_usage,
        selected,
        1
    )

    associations.append({
        "detection": detection,
        "indices": selected,
        "candidate_count": candidate_count,
        "status": status
    })

# ==========================================
# 7. OVERLAPPING OBJECT CHECK
# ==========================================

for item in associations:

    selected = item["indices"]

    shared_count = int(
        np.count_nonzero(
            point_usage[selected] > 1
        )
    )

    shared_fraction = (
        shared_count / len(selected)
        if len(selected) else 0.0
    )

    item["shared_points"] = shared_count

    if shared_fraction > 0.35:

        item["status"] = "uncertain"

# ==========================================
# 8. DRAW YOLO DETECTIONS
# ==========================================

detection_image = image.copy()

fusion_image = image.copy()


def draw_label(img, text, x, y, color):

    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), _ = cv2.getTextSize(
        text,
        font,
        0.43,
        1
    )

    x = max(
        0,
        min(x, w - tw - 8)
    )

    y = max(
        th + 7,
        min(y, h - 5)
    )

    cv2.rectangle(
        img,
        (x, y - th - 6),
        (x + tw + 7, y + 3),
        (15, 20, 30),
        -1
    )

    cv2.putText(
        img,
        text,
        (x + 3, y),
        font,
        0.43,
        color,
        1,
        cv2.LINE_AA
    )


# ==========================================
# 9. DRAW ASSOCIATED LIDAR POINTS
# ==========================================

for item in associations:

    detection = item["detection"]

    color = COLORS[detection["class"]]

    for index in item["indices"]:

        point = tuple(
            map(int, pixels[index])
        )

        point_color = (
            (255, 255, 255)
            if point_usage[index] > 1
            else color
        )

        cv2.circle(
            fusion_image,
            point,
            2,
            point_color,
            -1
        )

# ==========================================
# 10. DRAW BOUNDING BOXES AND LABELS
# ==========================================

rows = []

export_indices = []
export_ids = []

for item in associations:

    detection = item["detection"]

    object_id = detection["object_id"]

    name = detection["class"]

    confidence = detection["confidence"]

    selected = item["indices"]

    x1, y1, x2, y2 = detection["box"]

    color = COLORS[name]

    status = item["status"]

    status_color = (
        (0, 255, 0)
        if status == "lidar_candidate"
        else (0, 165, 255)
        if status == "uncertain"
        else (180, 180, 180)
    )

    cv2.rectangle(
        detection_image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    draw_label(
        detection_image,
        f"{name} {confidence:.0%}",
        x1,
        y1 - 5,
        color
    )

    cv2.rectangle(
        fusion_image,
        (x1, y1),
        (x2, y2),
        status_color,
        2
    )

    draw_label(
        fusion_image,
        (
            f"ID{object_id:02d} {name} | "
            f"{len(selected)} pts"
        ),
        x1,
        y1 - 5,
        status_color
    )

    rows.append({
        "frame_id": frame_id,
        "object_id": object_id,
        "class": name,
        "yolo_confidence": round(confidence, 4),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "candidate_points": item["candidate_count"],
        "associated_points": len(selected),
        "shared_points": item["shared_points"],
        "association_status": status
    })

    if len(selected):

        export_indices.extend(
            selected.tolist()
        )

        export_ids.extend(
            [object_id] * len(selected)
        )

    print(
        f"ID {object_id:02d} | "
        f"{name:15s} | "
        f"Confidence: {confidence:.2f} | "
        f"LiDAR points: {len(selected)} | "
        f"{status}"
    )

# ==========================================
# 11. SAVE ASSOCIATED POINTS
# ==========================================

export_indices = np.asarray(
    export_indices,
    dtype=int
)

export_ids = np.asarray(
    export_ids,
    dtype=int
)

np.savez_compressed(
    OUTPUT / "object_point_associations.npz",
    frame_id=frame_id,
    object_ids=export_ids,
    point_indices=export_indices,
    pixel_uv=pixels[export_indices],
    lidar_xyz=lidar_xyz[export_indices],
    camera_xyz=camera_xyz[export_indices],
    depth_m=depth[export_indices],
    intensity=intensity[export_indices]
)

# ==========================================
# 12. SAVE CSV OUTPUT
# ==========================================

fields = [
    "frame_id",
    "object_id",
    "class",
    "yolo_confidence",
    "x1", "y1", "x2", "y2",
    "candidate_points",
    "associated_points",
    "shared_points",
    "association_status"
]

with (
    OUTPUT / "object_associations.csv"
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

    writer.writerows(rows)

# ==========================================
# 13. SAVE IMAGES
# ==========================================

images = {
    "yolo_detections.png": detection_image,
    "yolo_lidar_fusion.png": fusion_image
}

for filename, img in images.items():

    if not cv2.imwrite(
        str(OUTPUT / filename),
        img
    ):
        raise IOError(f"Could not save {filename}")

# ==========================================
# 14. ASSOCIATION SUMMARY
# ==========================================

status_counts = Counter(
    row["association_status"]
    for row in rows
)

class_counts = Counter(
    row["class"]
    for row in rows
)

total_ms = (
    time.perf_counter() - start
) * 1000

summary = {
    "project": "RoadVision AI",
    "step": 44,
    "frame_id": frame_id,
    "model": "YOLOv8n",
    "detected_objects": len(rows),
    "lidar_candidates": status_counts[
        "lidar_candidate"
    ],
    "uncertain_associations": status_counts[
        "uncertain"
    ],
    "camera_only_objects": status_counts[
        "camera_only"
    ],
    "unique_associated_points": int(
        np.count_nonzero(point_usage)
    ),
    "shared_lidar_points": int(
        np.count_nonzero(point_usage > 1)
    ),
    "class_counts": dict(class_counts),
    "inference_ms": round(inference_ms, 2),
    "pipeline_ms": round(total_ms, 2),
    "association_method": "Heuristic depth groups",
    "object_ids": "Single-frame IDs",
    "purpose": "Research prototype"
}

(OUTPUT / "association_report.json").write_text(
    json.dumps(
        summary,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== ROADVISION AI ==========")

for key, value in summary.items():

    print(f"{key}: {value}")

# ==========================================
# 15. PROFESSIONAL DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(17, 10),
    facecolor="#0b111a",
    layout="constrained"
)

fig.suptitle(
    "RoadVision AI | YOLO-LiDAR Sensor Fusion",
    fontsize=20,
    fontweight="bold"
)

panels = [
    (image, "Original Camera"),
    (detection_image, "YOLO Object Detection"),
    (fusion_image, "LiDAR Object Association")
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
        fontsize=13
    )

    ax.axis("off")

ax = axes[1, 1]

ax.set_facecolor("#111c29")

if rows:

    chart_rows = sorted(
        rows,
        key=lambda row: row["associated_points"],
        reverse=True
    )[:12]

    labels = [
        f"ID{row['object_id']:02d} {row['class']}"
        for row in chart_rows
    ]

    counts = [
        row["associated_points"]
        for row in chart_rows
    ]

    chart_colors = [
        "#4dfa9e"
        if row["association_status"] ==
        "lidar_candidate"
        else "#ffa94d"
        if row["association_status"] ==
        "uncertain"
        else "#9ca3af"
        for row in chart_rows
    ]

    ax.barh(
        labels,
        counts,
        color=chart_colors
    )

    ax.invert_yaxis()

    ax.set_xlabel("Associated LiDAR points")

    ax.grid(
        axis="x",
        alpha=0.15
    )

else:

    ax.text(
        0.5, 0.5,
        "No road objects detected",
        ha="center",
        va="center",
        transform=ax.transAxes
    )

ax.set_title(
    "Object-wise LiDAR Point Support"
)

fig.supxlabel(
    f"Objects: {len(rows)} | "
    f"Candidates: {status_counts['lidar_candidate']} | "
    f"Uncertain: {status_counts['uncertain']} | "
    f"Camera only: {status_counts['camera_only']}",
    color="#70ffb0",
    fontsize=12
)

fig.savefig(
    OUTPUT / "association_dashboard.png",
    dpi=200,
    facecolor=fig.get_facecolor()
)

print("\nAll association outputs saved.")

print("Output folder:", OUTPUT)

plt.show()
plt.close(fig)

print("\nStep 44 execution finished.")