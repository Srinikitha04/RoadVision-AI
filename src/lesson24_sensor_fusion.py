from pathlib import Path
from itertools import product
import json
import csv
import time

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ==========================================
# ROADVISION AI - STEP 40
# LIDAR CAMERA SENSOR FUSION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FRAME_ID = "0000000000"

CALIB = ROOT / "data/kitti_raw/2011_09_26"
DRIVE = CALIB / "2011_09_26_drive_0005_sync"

IMAGE_PATH = DRIVE / "image_02/data" / f"{FRAME_ID}.png"
LIDAR_PATH = DRIVE / "velodyne_points/data" / f"{FRAME_ID}.bin"

BOX_PATH = (
    ROOT / "outputs/bounding_boxes"
    / FRAME_ID / "bounding_box_report.json"
)

OUTPUT = ROOT / "outputs/sensor_fusion" / FRAME_ID
OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD CALIBRATION
# ==========================================

def read_calibration(path):

    result = {}

    with open(path, "r") as file:

        for line in file:

            if ":" not in line:
                continue

            key, value = line.split(":", 1)

            try:
                result[key.strip()] = np.array(
                    [float(x) for x in value.split()]
                )
            except ValueError:
                continue

    return result


camera_calib = read_calibration(
    CALIB / "calib_cam_to_cam.txt"
)

lidar_calib = read_calibration(
    CALIB / "calib_velo_to_cam.txt"
)

P2 = camera_calib["P_rect_02"].reshape(3, 4)

R_rect = np.eye(4)
R_rect[:3, :3] = camera_calib[
    "R_rect_00"
].reshape(3, 3)

T_velo_cam = np.eye(4)

T_velo_cam[:3, :3] = lidar_calib["R"].reshape(3, 3)
T_velo_cam[:3, 3] = lidar_calib["T"]

TRANSFORM = P2 @ R_rect @ T_velo_cam


# ==========================================
# LOAD CAMERA AND LIDAR
# ==========================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

height, width = image.shape[:2]

raw = np.fromfile(
    LIDAR_PATH,
    dtype=np.float32
).reshape(-1, 4)

points = raw[:, :3]

points = points[
    np.isfinite(points).all(axis=1)
]

with open(BOX_PATH, "r") as file:
    box_report = json.load(file)

records = box_report["bounding_boxes"]


# ==========================================
# LIDAR TO CAMERA PROJECTION
# ==========================================

def project(xyz):

    homogeneous = np.column_stack([
        xyz,
        np.ones(len(xyz))
    ])

    projected = homogeneous @ TRANSFORM.T

    depth = projected[:, 2]

    uv = np.full((len(xyz), 2), np.nan)

    valid = depth > 0.1

    uv[valid] = (
        projected[valid, :2]
        / depth[valid, None]
    )

    return uv, depth


start = time.perf_counter()

uv, depth = project(points)

visible = (
    (depth > 0.1)
    & (uv[:, 0] >= 0)
    & (uv[:, 0] < width)
    & (uv[:, 1] >= 0)
    & (uv[:, 1] < height)
)

visible_uv = uv[visible]
visible_depth = depth[visible]

order = np.argsort(visible_depth)[::-1]

visible_uv = visible_uv[order]
visible_depth = visible_depth[order]

norm = Normalize(vmin=0, vmax=60, clip=True)

cmap = plt.get_cmap("turbo_r")

rgb_colors = (
    cmap(norm(visible_depth))[:, :3] * 255
).astype(np.uint8)


# ==========================================
# DEPTH COLOR OVERLAY
# ==========================================

depth_image = image.copy()

for pixel, color in zip(visible_uv, rgb_colors):

    x, y = np.rint(pixel).astype(int)

    if 0 <= x < width and 0 <= y < height:

        cv2.circle(
            depth_image,
            (x, y),
            2,
            tuple(int(c) for c in color),
            -1
        )

depth_image = cv2.addWeighted(
    image, 0.30,
    depth_image, 0.70,
    0
)


# ==========================================
# PROJECT 3D BOUNDING BOXES
# ==========================================

box_image = image.copy()
fusion_image = depth_image.copy()

signs = np.array(
    list(product([-1, 1], repeat=3))
)

edges = []

for i in range(8):

    for j in range(i + 1, 8):

        if np.sum(signs[i] != signs[j]) == 1:
            edges.append((i, j))


projected_records = []


def draw_box(canvas, segments, anchor, label):

    color = (255, 215, 0)

    for p1, p2 in segments:

        cv2.line(
            canvas,
            p1,
            p2,
            color,
            2,
            cv2.LINE_AA
        )

    x, y = anchor

    cv2.putText(
        canvas,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        4,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA
    )


for row in records:

    center = np.array(row["box_center"])
    extent = np.array(row["box_extent"])
    rotation = np.array(row["rotation_matrix"])

    corners = (
        signs * extent / 2
    ) @ rotation.T + center

    pixels, box_depth = project(corners)

    # Skip boxes crossing the camera near plane.
    if np.any(box_depth <= 0.1):
        continue

    if not np.isfinite(pixels).all():
        continue

    pixels = np.clip(
        pixels, -1000000, 1000000
    )

    pixels = np.rint(pixels).astype(int)

    segments = []

    for i, j in edges:

        p1 = tuple(map(int, pixels[i]))
        p2 = tuple(map(int, pixels[j]))

        accepted, q1, q2 = cv2.clipLine(
            (0, 0, width, height),
            p1,
            p2
        )

        if accepted:
            segments.append((q1, q2))

    if not segments:
        continue

    anchor_x = int(np.clip(
        pixels[:, 0].min(), 5, width - 120
    ))

    anchor_y = int(np.clip(
        pixels[:, 1].min() - 5, 15, height - 5
    ))

    label = (
        f"C{row['cluster_id']} "
        f"{row['centroid_distance_m']:.1f}m"
    )

    draw_box(
        box_image,
        segments,
        (anchor_x, anchor_y),
        label
    )

    draw_box(
        fusion_image,
        segments,
        (anchor_x, anchor_y),
        label
    )

    projected_records.append({
        "cluster_id": row["cluster_id"],
        "distance_m": row["centroid_distance_m"],
        "length_m": row["length_m"],
        "width_m": row["width_m"],
        "height_m": row["height_m"]
    })


elapsed = (time.perf_counter() - start) * 1000


# ==========================================
# SAVE OUTPUTS
# ==========================================

def save_image(name, rgb):

    success = cv2.imwrite(
        str(OUTPUT / name),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )

    if not success:
        raise IOError(f"Failed to save {name}")


save_image("original_camera.png", image)
save_image("lidar_depth_overlay.png", depth_image)
save_image("projected_3d_boxes.png", box_image)
save_image("sensor_fusion.png", fusion_image)

np.savez_compressed(
    OUTPUT / "projected_lidar_points.npz",
    pixels=visible_uv,
    depth=visible_depth
)

with open(
    OUTPUT / "projected_clusters.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "cluster_id",
            "distance_m",
            "length_m",
            "width_m",
            "height_m"
        ]
    )

    writer.writeheader()
    writer.writerows(projected_records)


report = {
    "step": 40,
    "frame_id": FRAME_ID,
    "total_lidar_points": len(points),
    "projected_points": len(visible_uv),
    "total_cluster_boxes": len(records),
    "projected_cluster_boxes": len(projected_records),
    "processing_time_ms": round(elapsed, 2),
    "camera_resolution": [width, height],
    "projection_matrix": TRANSFORM.tolist(),
    "note": (
        "Geometric sensor projection. "
        "Object classification and occlusion "
        "validation are not performed."
    )
}

with open(
    OUTPUT / "sensor_fusion_report.json", "w"
) as file:

    json.dump(report, file, indent=4)


# ==========================================
# TERMINAL REPORT
# ==========================================

print("=" * 65)
print("ROADVISION AI - LIDAR CAMERA SENSOR FUSION")
print("=" * 65)

for key, value in report.items():

    if key != "projection_matrix":
        print(f"{key}: {value}")

print("\nOutputs saved:", OUTPUT)


# ==========================================
# PROFESSIONAL DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 9)
)

fig.patch.set_facecolor("#0d1420")

fig.subplots_adjust(
    left=0.035,
    right=0.94,
    top=0.83,
    bottom=0.16,
    wspace=0.12,
    hspace=0.24
)

fig.suptitle(
    "ROADVISION AI | LiDAR Camera Sensor Fusion",
    fontsize=23,
    color="#38bdf8",
    fontweight="bold"
)

fig.text(
    0.5, 0.88,
    f"Frame: {FRAME_ID}  |  "
    f"Projected points: {len(visible_uv):,}  |  "
    f"Projected boxes: {len(projected_records)}  |  "
    f"Processing: {elapsed:.1f} ms",
    ha="center",
    color="#cbd5e1",
    fontsize=12
)

views = [
    ("01 | Original Camera", image),
    ("02 | LiDAR Depth Projection", depth_image),
    ("03 | Projected 3D Bounding Boxes", box_image),
    ("04 | Integrated Sensor Fusion", fusion_image)
]

for ax, (title, data) in zip(axes.flat, views):

    ax.imshow(data)

    ax.set_title(
        title,
        color="#38bdf8",
        fontsize=13
    )

    ax.axis("off")


# Depth color scale

color_axis = fig.add_axes(
    [0.25, 0.105, 0.50, 0.018]
)

colorbar = fig.colorbar(
    ScalarMappable(norm=norm, cmap=cmap),
    cax=color_axis,
    orientation="horizontal",
    extend="max"
)

colorbar.set_label("Camera depth (m)")


# ==========================================
# INTERACTIVE CONTROLS
# ==========================================

def open_view(index):

    title, data = views[index]

    detail, ax = plt.subplots(figsize=(15, 6))

    detail.patch.set_facecolor("#0d1420")

    ax.imshow(data)
    ax.set_title(title, color="#38bdf8")
    ax.axis("off")

    detail.tight_layout()
    detail.show()


def save_dashboard(event=None):

    fig.savefig(
        OUTPUT / "sensor_fusion_dashboard.png",
        dpi=180,
        facecolor=fig.get_facecolor()
    )

    print("Dashboard saved successfully.")


def keyboard(event):

    if event.key in ["1", "2", "3", "4"]:
        open_view(int(event.key) - 1)

    elif event.key == "s":
        save_dashboard()

    elif event.key == "q":
        plt.close("all")


buttons = []

button_names = [
    "Camera",
    "Depth",
    "3D Boxes",
    "Fusion",
    "Save",
    "Close"
]

for i, name in enumerate(button_names):

    button_ax = fig.add_axes([
        0.035 + i * 0.155,
        0.025,
        0.145,
        0.045
    ])

    button = Button(
        button_ax,
        name,
        color="#1e3a5f",
        hovercolor="#2563eb"
    )

    button.label.set_color("white")

    if i < 4:
        button.on_clicked(
            lambda event, index=i: open_view(index)
        )

    elif i == 4:
        button.on_clicked(save_dashboard)

    else:
        button.on_clicked(
            lambda event: plt.close("all")
        )

    buttons.append(button)


fig.canvas.mpl_connect(
    "key_press_event",
    keyboard
)

save_dashboard()

print("\nDASHBOARD HOTKEYS")
print("1 : Original camera")
print("2 : LiDAR depth overlay")
print("3 : Projected 3D boxes")
print("4 : Integrated fusion")
print("S : Save dashboard")
print("Q : Close windows")

plt.show()

print("\nSTEP 40 EXECUTION FINISHED")