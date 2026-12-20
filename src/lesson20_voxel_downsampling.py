"""
ROADVISION AI
Lesson 20 - Step 36
Advanced LiDAR Voxel Downsampling
"""

from pathlib import Path
from time import perf_counter
import csv
import json

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

FRAME_ID = "0000000000"

INPUT = (
    ROOT / "outputs"
    / "noise_removal"
    / FRAME_ID
    / "clean_points.npy"
)

OUTPUT = (
    ROOT / "outputs"
    / "voxel_downsampling"
    / FRAME_ID
)

OUTPUT.mkdir(parents=True, exist_ok=True)

VOXEL_SIZES = [0.05, 0.10, 0.20, 0.40]

COLORS = [
    [0.15, 0.75, 1.0],
    [0.15, 0.95, 0.55],
    [1.0, 0.75, 0.15],
    [1.0, 0.30, 0.30]
]


# ==========================================
# 2. LOAD FILTERED POINTS
# ==========================================

if not INPUT.exists():
    raise FileNotFoundError(
        f"Step 35 output not found:\n{INPUT}"
    )

raw = np.load(INPUT)

if raw.ndim != 2 or raw.shape[1] < 3:
    raise ValueError("Invalid point cloud shape.")

raw = raw[np.isfinite(raw).all(axis=1)]

if len(raw) == 0:
    raise ValueError("Point cloud is empty.")

xyz = raw[:, :3].astype(np.float64)

original_count = len(xyz)

cloud = o3d.geometry.PointCloud()

cloud.points = o3d.utility.Vector3dVector(
    xyz
)

cloud.paint_uniform_color(
    [0.15, 0.75, 1.0]
)

print("=" * 65)
print("ROADVISION AI - VOXEL DOWNSAMPLING")
print("=" * 65)

print("Frame ID:", FRAME_ID)
print("Input points:", original_count)

print("Input source: Step 35 filtered cloud")


# ==========================================
# 3. VOXEL DOWNSAMPLING
# ==========================================

results = []
clouds = {}

for size, color in zip(
    VOXEL_SIZES, COLORS
):

    start = perf_counter()

    downsampled = cloud.voxel_down_sample(
        voxel_size=size
    )

    elapsed = (
        perf_counter() - start
    ) * 1000

    count = len(downsampled.points)

    removed = original_count - count

    retention = (
        count / original_count
    ) * 100

    reduction = (
        removed / original_count
    ) * 100

    downsampled.paint_uniform_color(
        color
    )

    clouds[size] = downsampled

    name = f"voxel_{size:.2f}"

    ply_path = OUTPUT / f"{name}.ply"

    success = o3d.io.write_point_cloud(
        str(ply_path),
        downsampled
    )

    if not success:
        raise IOError(
            f"Export failed: {ply_path}"
        )

    np.save(
        OUTPUT / f"{name}.npy",
        np.asarray(downsampled.points)
    )

    result = {
        "voxel_size_m": size,
        "input_points": original_count,
        "output_points": count,
        "reduced_points": removed,
        "retention_percent": retention,
        "reduction_percent": reduction,
        "processing_time_ms": elapsed
    }

    results.append(result)

    print("\n" + "-" * 50)
    print(f"Voxel size: {size:.2f} m")
    print(f"Output points: {count:,}")
    print(f"Reduced points: {removed:,}")
    print(f"Retention: {retention:.2f}%")
    print(f"Reduction: {reduction:.2f}%")
    print(f"Time: {elapsed:.2f} ms")


# ==========================================
# 4. RECOMMEND VOXEL SIZE
# ==========================================

# Initial heuristic:
# Prefer the largest tested voxel size
# retaining at least 40% of input points.

eligible = [
    r for r in results
    if r["retention_percent"] >= 40
]

if eligible:
    recommended = max(
        eligible,
        key=lambda r: r["voxel_size_m"]
    )
else:
    recommended = max(
        results,
        key=lambda r: r["retention_percent"]
    )

best_size = recommended["voxel_size_m"]

best_cloud = clouds[best_size]

best_points = np.asarray(
    best_cloud.points
)

print("\n" + "=" * 65)
print("INITIAL RECOMMENDED CONFIGURATION")
print("=" * 65)

print(f"Voxel size: {best_size:.2f} m")

print(
    "Optimized points:",
    len(best_points)
)

print(
    f"Reduction: "
    f"{recommended['reduction_percent']:.2f}%"
)

print(
    "Note: Recommendation is based on "
    "point retention, not detection accuracy."
)


# ==========================================
# 5. EXPORT OPTIMIZED POINT CLOUD
# ==========================================

if not o3d.io.write_point_cloud(
    str(OUTPUT / "optimized_cloud.ply"),
    best_cloud
):
    raise IOError("Optimized export failed.")

np.save(
    OUTPUT / "optimized_points.npy",
    best_points
)


# ==========================================
# 6. SAVE CSV AND JSON REPORTS
# ==========================================

with open(
    OUTPUT / "voxel_comparison.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

report = {
    "project": "RoadVision AI",
    "step": 36,
    "frame_id": FRAME_ID,
    "input_points": original_count,
    "algorithm": "Voxel Downsampling",
    "tested_configurations": results,
    "recommended_configuration": recommended,
    "selection_method": (
        "Largest tested voxel retaining "
        "at least 40 percent of input points; "
        "otherwise highest retention."
    ),
    "limitations": (
        "Retention is not detection accuracy. "
        "Intensity is not preserved in XYZ exports."
    )
}

with open(
    OUTPUT / "voxel_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ==========================================
# 7. COMPARISON DASHBOARD
# ==========================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    layout="constrained"
)

fig.patch.set_facecolor("#0b1220")

fig.suptitle(
    "ROADVISION AI | Point Cloud Optimization",
    fontsize=20,
    fontweight="bold",
    color="#38bdf8"
)

axes = axes.flatten()

limit = max(
    1.0,
    float(np.abs(xyz[:, :2]).max())
)

datasets = [
    (
        xyz,
        "Original Filtered Cloud",
        "#38bdf8"
    )
]

plot_colors = [
    "#38bdf8",
    "#22c55e",
    "#fbbf24",
    "#ef4444"
]

for size, color in zip(
    VOXEL_SIZES, plot_colors
):

    datasets.append(
        (
            np.asarray(clouds[size].points),
            f"Voxel {size:.2f} m",
            color
        )
    )

for ax, dataset in zip(
    axes[:5], datasets
):

    points, title, color = dataset

    ax.scatter(
        -points[:, 1],
        points[:, 0],
        s=0.65,
        c=color,
        linewidths=0
    )

    ax.set_title(
        f"{title}\n{len(points):,} points",
        fontsize=11,
        pad=10
    )

    ax.set_xlabel(
        "Lateral distance (m)"
    )

    ax.set_ylabel(
        "Forward distance (m)"
    )

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    ax.set_aspect("equal")
    ax.set_facecolor("#111827")
    ax.grid(alpha=0.15)


# ==========================================
# 8. PERFORMANCE CHART
# ==========================================

ax = axes[5]

labels = [
    f"{r['voxel_size_m']:.2f} m"
    for r in results
]

reductions = [
    r["reduction_percent"]
    for r in results
]

bars = ax.bar(
    labels,
    reductions,
    color=plot_colors,
    width=0.6
)

ax.set_title(
    "Point Reduction Comparison",
    fontsize=12,
    color="#38bdf8",
    pad=12
)

ax.set_ylabel("Reduction (%)")
ax.set_ylim(0, 110)
ax.set_facecolor("#111827")

ax.grid(
    axis="y",
    alpha=0.15
)

for bar, value in zip(
    bars, reductions
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.1f}%",
        ha="center",
        fontsize=10
    )

ax.text(
    0.5,
    0.96,
    f"Initial recommendation: {best_size:.2f} m",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=10,
    color="#4ade80"
)

fig.savefig(
    OUTPUT / "voxel_dashboard.png",
    dpi=180,
    facecolor=fig.get_facecolor()
)

print("\nOutputs saved to:")
print(OUTPUT)

plt.show()
plt.close(fig)


# ==========================================
# 9. INTERACTIVE 3D VIEWER
# ==========================================

viewer = (
    o3d.visualization
    .VisualizerWithKeyCallback()
)

created = viewer.create_window(
    window_name=(
        "RoadVision AI | 3D Voxel Optimization"
    ),
    width=1400,
    height=850
)

if not created:
    raise RuntimeError(
        "3D viewer could not open."
    )

try:

    active_cloud = o3d.geometry.PointCloud(
        cloud
    )

    viewer.add_geometry(active_cloud)

    options = viewer.get_render_option()

    options.background_color = np.array(
        [0.015, 0.025, 0.045]
    )

    options.point_size = 3.0

    viewer.poll_events()
    viewer.update_renderer()

    control = viewer.get_view_control()

    center = cloud.get_center()

    # Switch point cloud without
    # resetting the current camera.

    def switch_cloud(source, label):

        def callback(vis):

            active_cloud.points = (
                o3d.utility.Vector3dVector(
                    np.asarray(source.points)
                )
            )

            active_cloud.colors = (
                o3d.utility.Vector3dVector(
                    np.asarray(source.colors)
                )
            )

            vis.update_geometry(active_cloud)
            vis.update_renderer()

            print(
                f"Viewing: {label} | "
                f"{len(source.points):,} points"
            )

            return False

        return callback


    # ======================================
    # 10. CAMERA AND ZOOM CONTROLS
    # ======================================

    def perspective(vis):

        control.set_lookat(center)
        control.set_front(
            [-0.65, -0.45, 0.60]
        )
        control.set_up([0, 0, 1])
        control.set_zoom(0.70)

        vis.update_renderer()

        return False

    def top_view(vis):

        control.set_lookat(center)
        control.set_front([0, 0, 1])
        control.set_up([1, 0, 0])
        control.set_zoom(0.70)

        vis.update_renderer()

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
            options.point_size + 1,
            10
        )

        vis.update_renderer()

        return False

    def decrease_size(vis):

        options.point_size = max(
            options.point_size - 1,
            1
        )

        vis.update_renderer()

        return False


    # ======================================
    # 11. REGISTER HOTKEYS
    # ======================================

    viewer.register_key_callback(
        ord("0"),
        switch_cloud(
            cloud,
            "Original filtered cloud"
        )
    )

    for key, size in zip(
        ["3", "4", "5", "6"],
        VOXEL_SIZES
    ):

        viewer.register_key_callback(
            ord(key),
            switch_cloud(
                clouds[size],
                f"Voxel {size:.2f} m"
            )
        )

    viewer.register_key_callback(
        ord("B"),
        switch_cloud(
            best_cloud,
            "Recommended configuration"
        )
    )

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

    print("\n" + "=" * 65)
    print("INTERACTIVE 3D VIEWER CONTROLS")
    print("=" * 65)

    print("0 : Original filtered cloud")
    print("1 : Perspective view")
    print("2 : Top view")
    print("3 : Voxel 0.05 m")
    print("4 : Voxel 0.10 m")
    print("5 : Voxel 0.20 m")
    print("6 : Voxel 0.40 m")
    print("B : Recommended cloud")
    print("Z : Zoom in")
    print("X : Zoom out")
    print("P : Increase point size")
    print("M : Decrease point size")
    print("Mouse drag : Rotate")
    print("Q : Close viewer")

    viewer.run()

finally:

    viewer.destroy_window()

print("\nSTEP 36 EXECUTION FINISHED")
