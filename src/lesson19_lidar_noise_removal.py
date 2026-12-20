"""
RoadVision AI
Lesson 19 - Step 35
LiDAR Statistical Outlier Removal
"""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


# 1. Project configuration

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT / "data" / "kitti_raw"
    / "2011_09_26"
    / "2011_09_26_drive_0005_sync"
    / "velodyne_points" / "data"
)

OUTPUT = ROOT / "outputs" / "noise_removal"
OUTPUT.mkdir(parents=True, exist_ok=True)

FRAME_INDEX = 0

NB_NEIGHBORS = 20
STD_RATIO = 2.0


# 2. Load raw LiDAR frame

files = sorted(DATA.glob("*.bin"))

if not files:
    raise FileNotFoundError(
        f"No LiDAR files found: {DATA}"
    )

file = files[FRAME_INDEX]

raw = np.fromfile(
    file, dtype=np.float32
).reshape(-1, 4)

raw = raw[np.isfinite(raw).all(axis=1)]

if len(raw) <= NB_NEIGHBORS:
    raise ValueError("Insufficient valid points.")

xyz = raw[:, :3]

print("=" * 55)
print("ROADVISION AI - LIDAR NOISE REMOVAL")
print("=" * 55)
print("Frame ID:", file.stem)
print("Original points:", len(raw))


# 3. Create Open3D point cloud

cloud = o3d.geometry.PointCloud()

cloud.points = o3d.utility.Vector3dVector(
    xyz.astype(np.float64)
)


# 4. Statistical outlier removal

start = perf_counter()

clean_cloud, indices = (
    cloud.remove_statistical_outlier(
        nb_neighbors=NB_NEIGHBORS,
        std_ratio=STD_RATIO
    )
)

elapsed = (perf_counter() - start) * 1000

indices = np.asarray(indices, dtype=int)

mask = np.zeros(len(raw), dtype=bool)
mask[indices] = True

clean_points = raw[mask]
noise_points = raw[~mask]

noise_cloud = cloud.select_by_index(
    indices.tolist(),
    invert=True
)


# 5. Performance statistics

total = len(raw)
retained = len(clean_points)
removed = len(noise_points)

removed_percent = removed / total * 100
retained_percent = retained / total * 100

print("Retained points:", retained)
print("Removed points:", removed)
print(f"Removed percentage: {removed_percent:.2f}%")
print(f"Retained percentage: {retained_percent:.2f}%")
print(f"Filtering time: {elapsed:.2f} ms")


# 6. Assign visualization colors

clean_cloud.paint_uniform_color(
    [0.1, 0.8, 0.9]
)

noise_cloud.paint_uniform_color(
    [1.0, 0.15, 0.15]
)

combined_cloud = clean_cloud + noise_cloud


# 7. Save point cloud outputs

frame_output = OUTPUT / file.stem
frame_output.mkdir(
    parents=True,
    exist_ok=True
)

if retained:
    if not o3d.io.write_point_cloud(
        str(frame_output / "clean_cloud.ply"),
        clean_cloud
    ):
        raise IOError("Clean cloud export failed.")

if removed:
    if not o3d.io.write_point_cloud(
        str(frame_output / "removed_outliers.ply"),
        noise_cloud
    ):
        raise IOError("Outlier export failed.")

if not o3d.io.write_point_cloud(
    str(frame_output / "classified_cloud.ply"),
    combined_cloud
):
    raise IOError("Combined cloud export failed.")

np.save(
    frame_output / "clean_points.npy",
    clean_points
)

np.save(
    frame_output / "removed_points.npy",
    noise_points
)


# 8. Save performance report

report = {
    "frame_id": file.stem,
    "algorithm": "Statistical Outlier Removal",
    "nb_neighbors": NB_NEIGHBORS,
    "std_ratio": STD_RATIO,
    "original_points": total,
    "retained_points": retained,
    "removed_points": removed,
    "removed_percentage": removed_percent,
    "retained_percentage": retained_percent,
    "filtering_time_ms": elapsed
}

(frame_output / "noise_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)


# 9. Before and after comparison

plt.style.use("dark_background")

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6),
    layout="constrained"
)

fig.patch.set_facecolor("#0b1220")

fig.suptitle(
    "ROADVISION AI | LiDAR Noise Removal",
    fontsize=18,
    color="#38bdf8",
    fontweight="bold"
)

datasets = [
    (raw, "01 | Original Point Cloud", "#38bdf8"),
    (noise_points, "02 | Rejected Outliers", "#ef4444"),
    (clean_points, "03 | Filtered Point Cloud", "#22d3ee")
]

limit = max(
    1.0,
    float(np.abs(raw[:, :2]).max())
)

for ax, (points, title, color) in zip(
    axes, datasets
):

    ax.scatter(
        -points[:, 1],
        points[:, 0],
        s=0.7,
        c=color,
        linewidths=0
    )

    ax.set_title(
        f"{title}\n{len(points):,} points",
        fontsize=11,
        pad=12
    )

    ax.set_xlabel("Lateral distance (m)")
    ax.set_ylabel("Forward distance (m)")

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    ax.set_aspect("equal")
    ax.grid(alpha=0.15)
    ax.set_facecolor("#111827")

fig.savefig(
    frame_output / "noise_comparison.png",
    dpi=180,
    facecolor=fig.get_facecolor()
)

print("\nOutputs saved to:")
print(frame_output)

plt.show()
plt.close(fig)


# 10. Interactive 3D visualization

viewer = (
    o3d.visualization
    .VisualizerWithKeyCallback()
)

created = viewer.create_window(
    window_name="RoadVision AI | 3D Noise Analysis",
    width=1400,
    height=850
)

if not created:
    raise RuntimeError("3D viewer could not open.")

try:

    viewer.add_geometry(combined_cloud)

    options = viewer.get_render_option()

    options.background_color = np.array(
        [0.015, 0.025, 0.045]
    )

    options.point_size = 3.0

    control = viewer.get_view_control()

    def perspective(vis):

        control.set_lookat([0, 0, 0])
        control.set_front([-0.65, -0.45, 0.60])
        control.set_up([0, 0, 1])
        control.set_zoom(0.70)

        return False

    def top_view(vis):

        control.set_lookat([0, 0, 0])
        control.set_front([0, 0, 1])
        control.set_up([1, 0, 0])
        control.set_zoom(0.70)

        return False

    def zoom_in(vis):
        control.scale(1)
        vis.update_renderer()
        return False

    def zoom_out(vis):
        control.scale(-1)
        vis.update_renderer()
        return False

    def increase_size(vis):
        options.point_size = min(
            options.point_size + 1, 10
        )
        return False

    def decrease_size(vis):
        options.point_size = max(
            options.point_size - 1, 1
        )
        return False

    viewer.register_key_callback(
        ord("1"), perspective
    )

    viewer.register_key_callback(
        ord("2"), top_view
    )

    viewer.register_key_callback(
        ord("Z"), zoom_in
    )

    viewer.register_key_callback(
        ord("X"), zoom_out
    )

    viewer.register_key_callback(
        ord("P"), increase_size
    )

    viewer.register_key_callback(
        ord("M"), decrease_size
    )

    perspective(viewer)

    print("\n3D VIEWER")
    print("Cyan: Retained points")
    print("Red : Rejected outliers")
    print("Z/X : Zoom in/out")
    print("P/M : Point size")
    print("1/2 : Perspective/top view")
    print("Q   : Close viewer")

    viewer.run()

finally:
    viewer.destroy_window()
