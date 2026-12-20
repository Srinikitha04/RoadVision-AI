from pathlib import Path
import csv
import json
import time

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon


# ==========================================
# ROADVISION AI - STEP 39
# AUTOMATIC 3D BOUNDING BOXES
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
FRAME_ID = "0000000000"

INPUT = ROOT / "outputs" / "obstacle_clustering" / FRAME_ID
GROUND = ROOT / "outputs" / "ground_segmentation" / FRAME_ID
OUTPUT = ROOT / "outputs" / "bounding_boxes" / FRAME_ID

OUTPUT.mkdir(parents=True, exist_ok=True)

points = np.load(INPUT / "obstacle_points.npy")[:, :3]
labels = np.load(INPUT / "cluster_labels.npy").reshape(-1)
ground = np.load(GROUND / "ground_points.npy")[:, :3]

if len(points) != len(labels):
    raise ValueError("Point and label counts do not match.")

cluster_ids = np.unique(labels[labels >= 0])

aabb_list = []
obb_list = []
records = []

colors = plt.cm.tab20(
    np.linspace(0, 1, max(len(cluster_ids), 1))
)[:, :3]

point_colors = np.full((len(points), 3), 0.35)

start = time.perf_counter()


def create_cloud(xyz, rgb):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)

    if np.asarray(rgb).ndim == 1:
        cloud.paint_uniform_color(rgb)
    else:
        cloud.colors = o3d.utility.Vector3dVector(rgb)

    return cloud


# ==========================================
# GENERATE BOUNDING BOXES
# ==========================================

for index, cluster_id in enumerate(cluster_ids):

    mask = labels == cluster_id
    cluster = points[mask]

    if len(cluster) < 3:
        continue

    color = colors[index]
    point_colors[mask] = color

    cloud = create_cloud(cluster, color)

    # Axis-aligned bounding box
    aabb = cloud.get_axis_aligned_bounding_box()
    aabb.color = (0.0, 0.8, 1.0)

    # Ground-aligned oriented bounding box
    xy = cluster[:, :2]
    centered = xy - xy.mean(axis=0)

    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    direction = eigenvectors[:, -1]
    yaw = np.arctan2(direction[1], direction[0])

    c = np.cos(yaw)
    s = np.sin(yaw)

    rotation = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])

    local = cluster @ rotation

    minimum = local.min(axis=0)
    maximum = local.max(axis=0)

    extent = np.maximum(maximum - minimum, 0.01)

    center_local = (minimum + maximum) / 2
    center_world = rotation @ center_local

    obb = o3d.geometry.OrientedBoundingBox(
        center_world,
        rotation,
        extent
    )

    obb.color = (1.0, 0.8, 0.0)

    centroid = cluster.mean(axis=0)

    distance = float(np.linalg.norm(centroid[:2]))

    nearest_point = float(
        np.min(np.linalg.norm(cluster[:, :2], axis=1))
    )

    records.append({
        "cluster_id": int(cluster_id),
        "points": int(len(cluster)),
        "length_m": round(float(max(extent[:2])), 3),
        "width_m": round(float(min(extent[:2])), 3),
        "height_m": round(float(extent[2]), 3),
        "centroid_x": round(float(centroid[0]), 3),
        "centroid_y": round(float(centroid[1]), 3),
        "centroid_z": round(float(centroid[2]), 3),
        "centroid_distance_m": round(distance, 3),
        "nearest_point_distance_m": round(nearest_point, 3),
        "box_center": center_world.tolist(),
        "box_extent": extent.tolist(),
        "rotation_matrix": rotation.tolist(),
        "yaw_deg": round(float(np.degrees(yaw)), 3)
    })

    aabb_list.append(aabb)
    obb_list.append(obb)


elapsed = (time.perf_counter() - start) * 1000

records.sort(key=lambda item: item["centroid_distance_m"])

cluster_cloud = create_cloud(points, point_colors)

ground_mask = (
    (ground[:, 0] >= 0) &
    (ground[:, 0] <= 45) &
    (np.abs(ground[:, 1]) <= 15)
)

ground_cloud = create_cloud(
    ground[ground_mask],
    [0.20, 0.25, 0.30]
)


# ==========================================
# SAVE OUTPUTS
# ==========================================

csv_records = [
    {
        key: value
        for key, value in row.items()
        if key not in (
            "box_center",
            "box_extent",
            "rotation_matrix"
        )
    }
    for row in records
]

if csv_records:
    with open(
        OUTPUT / "bounding_boxes.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(csv_records[0].keys())
        )

        writer.writeheader()
        writer.writerows(csv_records)


report = {
    "step": 39,
    "frame_id": FRAME_ID,
    "total_clusters": int(len(cluster_ids)),
    "generated_boxes": len(records),
    "processing_time_ms": round(elapsed, 3),
    "method": "AABB and ground-aligned PCA OBB",
    "note": "Geometric cluster boxes, not verified object detections.",
    "bounding_boxes": records
}

with open(
    OUTPUT / "bounding_box_report.json", "w"
) as file:
    json.dump(report, file, indent=4)


def save_box_lines(boxes, filename):

    combined = o3d.geometry.LineSet()

    for box in boxes:

        if isinstance(
            box, o3d.geometry.AxisAlignedBoundingBox
        ):
            lines = (
                o3d.geometry.LineSet
                .create_from_axis_aligned_bounding_box(box)
            )
        else:
            lines = (
                o3d.geometry.LineSet
                .create_from_oriented_bounding_box(box)
            )

        lines.paint_uniform_color(box.color)
        combined += lines

    if boxes:
        o3d.io.write_line_set(
            str(OUTPUT / filename),
            combined
        )


save_box_lines(aabb_list, "aabb_boxes.ply")
save_box_lines(obb_list, "obb_boxes.ply")

o3d.io.write_point_cloud(
    str(OUTPUT / "clustered_objects.ply"),
    cluster_cloud
)


# ==========================================
# TERMINAL REPORT
# ==========================================

print("=" * 70)
print("ROADVISION AI - AUTOMATIC 3D BOUNDING BOXES")
print("=" * 70)

print("Step:", 39)
print("Frame ID:", FRAME_ID)
print("Total clusters:", len(cluster_ids))
print("AABB boxes:", len(aabb_list))
print("OBB boxes:", len(obb_list))
print(f"Processing time: {elapsed:.2f} ms")

print("\nNEAREST CLUSTER DIMENSIONS")

for row in records[:10]:

    print(
        f"C{row['cluster_id']} | "
        f"Distance: {row['centroid_distance_m']:.2f} m | "
        f"L: {row['length_m']:.2f} m | "
        f"W: {row['width_m']:.2f} m | "
        f"H: {row['height_m']:.2f} m"
    )

print("\nOutputs saved:", OUTPUT)


# ==========================================
# PROFESSIONAL DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 9),
    constrained_layout=True
)

fig.patch.set_facecolor("#0d1420")

fig.suptitle(
    "ROADVISION AI | Automatic 3D Bounding Boxes",
    fontsize=23,
    color="#38bdf8",
    fontweight="bold"
)

for ax in axes.flat:
    ax.set_facecolor("#101827")
    ax.grid(alpha=0.15)


def plot_cloud(ax):

    ax.scatter(
        points[:, 1],
        points[:, 0],
        c=point_colors,
        s=1
    )

    ax.set_xlim(-15, 15)
    ax.set_ylim(0, 45)
    ax.set_xlabel("Lateral distance (m)")
    ax.set_ylabel("Forward distance (m)")
    ax.set_aspect("equal")


plot_cloud(axes[0, 0])
axes[0, 0].set_title("01 | Clustered Point Cloud")

plot_cloud(axes[0, 1])

for box in aabb_list:

    low = box.get_min_bound()
    high = box.get_max_bound()

    rectangle = Rectangle(
        (low[1], low[0]),
        high[1] - low[1],
        high[0] - low[0],
        fill=False,
        edgecolor="#38bdf8",
        linewidth=1.3
    )

    axes[0, 1].add_patch(rectangle)

axes[0, 1].set_title("02 | Axis-Aligned Bounding Boxes")

plot_cloud(axes[1, 0])

for box in obb_list:

    dx, dy = box.extent[:2] / 2

    corners = np.array([
        [-dx, -dy, 0],
        [ dx, -dy, 0],
        [ dx,  dy, 0],
        [-dx,  dy, 0]
    ])

    world = corners @ box.R.T + box.center

    polygon = Polygon(
        world[:, [1, 0]],
        closed=True,
        fill=False,
        edgecolor="#facc15",
        linewidth=1.4
    )

    axes[1, 0].add_patch(polygon)

axes[1, 0].set_title("03 | Oriented Bounding Boxes")

nearest = records[:8]

names = [
    f"C{row['cluster_id']}"
    for row in nearest
]

x = np.arange(len(nearest))

axes[1, 1].bar(
    x - 0.25,
    [row["length_m"] for row in nearest],
    width=0.25,
    label="Length",
    color="#38bdf8"
)

axes[1, 1].bar(
    x,
    [row["width_m"] for row in nearest],
    width=0.25,
    label="Width",
    color="#22c55e"
)

axes[1, 1].bar(
    x + 0.25,
    [row["height_m"] for row in nearest],
    width=0.25,
    label="Height",
    color="#facc15"
)

axes[1, 1].set_xticks(x, names)
axes[1, 1].set_ylabel("Estimated dimension (m)")
axes[1, 1].set_title("04 | Nearest Cluster Dimensions")
axes[1, 1].legend()

fig.savefig(
    OUTPUT / "bounding_box_dashboard.png",
    dpi=180,
    facecolor=fig.get_facecolor()
)

plt.show()
plt.close("all")


# ==========================================
# INTERACTIVE 3D VIEWER
# ==========================================

print("\n" + "=" * 70)
print("3D VIEWER CONTROLS")
print("=" * 70)

print("0 : Ground + clusters + OBB")
print("A : Axis-aligned boxes")
print("O : Oriented boxes")
print("C : Clusters only")
print("B : Bounding boxes only")
print("1 : Perspective view")
print("2 : Top view")
print("Z : Zoom in")
print("X : Zoom out")
print("P : Increase point size")
print("M : Decrease point size")
print("Mouse drag : Rotate")
print("Mouse wheel : Zoom")
print("Q : Close viewer")


vis = o3d.visualization.VisualizerWithKeyCallback()

created = vis.create_window(
    window_name="RoadVision AI - 3D Bounding Boxes",
    width=1280,
    height=800
)

if not created:
    print("Unable to create Open3D window.")
    raise SystemExit(1)

options = vis.get_render_option()

options.background_color = np.array(
    [0.015, 0.020, 0.035]
)

options.point_size = 3.0
options.line_width = 2.0

state = {
    "active": [],
    "zoom": 0.65
}


def show_geometry(viewer, geometries):

    for geometry in state["active"]:
        viewer.remove_geometry(
            geometry,
            reset_bounding_box=False
        )

    for geometry in geometries:
        viewer.add_geometry(
            geometry,
            reset_bounding_box=False
        )

    state["active"] = list(geometries)

    return False


def combined_view(viewer):
    return show_geometry(
        viewer,
        [ground_cloud, cluster_cloud] + obb_list
    )


def aabb_view(viewer):
    return show_geometry(
        viewer,
        [ground_cloud, cluster_cloud] + aabb_list
    )


def obb_view(viewer):
    return show_geometry(
        viewer,
        [ground_cloud, cluster_cloud] + obb_list
    )


def cluster_view(viewer):
    return show_geometry(
        viewer,
        [cluster_cloud]
    )


def boxes_only(viewer):
    return show_geometry(
        viewer,
        obb_list
    )


def perspective(viewer):

    control = viewer.get_view_control()

    control.set_lookat([15, 0, -0.5])
    control.set_front([-0.6, -0.5, 0.8])
    control.set_up([0, 0, 1])
    control.set_zoom(state["zoom"])

    return False


def top_view(viewer):

    control = viewer.get_view_control()

    control.set_lookat([20, 0, 0])
    control.set_front([0, 0, 1])
    control.set_up([1, 0, 0])
    control.set_zoom(state["zoom"])

    return False


def zoom_in(viewer):

    state["zoom"] = min(
        2.0, state["zoom"] * 1.15
    )

    viewer.get_view_control().set_zoom(
        state["zoom"]
    )

    return False


def zoom_out(viewer):

    state["zoom"] = max(
        0.02, state["zoom"] / 1.15
    )

    viewer.get_view_control().set_zoom(
        state["zoom"]
    )

    return False


def larger_points(viewer):

    option = viewer.get_render_option()

    option.point_size = min(
        10.0, option.point_size + 1
    )

    return False


def smaller_points(viewer):

    option = viewer.get_render_option()

    option.point_size = max(
        1.0, option.point_size - 1
    )

    return False


def close_viewer(viewer):
    viewer.close()
    return False


callbacks = {
    "0": combined_view,
    "A": aabb_view,
    "O": obb_view,
    "C": cluster_view,
    "B": boxes_only,
    "1": perspective,
    "2": top_view,
    "Z": zoom_in,
    "X": zoom_out,
    "P": larger_points,
    "M": smaller_points,
    "Q": close_viewer
}

for key, callback in callbacks.items():
    vis.register_key_callback(
        ord(key),
        callback
    )

initial = [
    ground_cloud,
    cluster_cloud
] + obb_list

for geometry in initial:
    vis.add_geometry(geometry)

state["active"] = initial

vis.poll_events()
vis.update_renderer()

vis.run()
vis.destroy_window()

print("\nSTEP 39 EXECUTION FINISHED")