from pathlib import Path
from time import perf_counter
import json
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FRAME = "0000000000"

INPUT = ROOT / "outputs" / "voxel_downsampling" / FRAME / "optimized_points.npy"
OUTPUT = ROOT / "outputs" / "ground_segmentation" / FRAME

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load Step 36 optimized points
points = np.load(INPUT)[:, :3]
points = points[np.isfinite(points).all(axis=1)]

if len(points) < 100:
    raise ValueError("Insufficient LiDAR points.")

x, y, z = points.T

# Select potential ground points
mask = (
    (np.abs(x) <= 40) &
    (np.abs(y) <= 20) &
    (z >= -3.0) &
    (z <= -0.8)
)

candidates = points[mask]

if len(candidates) < 100:
    raise ValueError("Insufficient ground candidates.")

candidate_cloud = o3d.geometry.PointCloud()
candidate_cloud.points = o3d.utility.Vector3dVector(
    candidates
)

# RANSAC ground plane detection
o3d.utility.random.seed(42)

start = perf_counter()

plane, inliers = candidate_cloud.segment_plane(
    distance_threshold=0.15,
    ransac_n=3,
    num_iterations=1500
)

a, b, c, d = plane

normal = np.array([a, b, c])
norm = np.linalg.norm(normal)

angle = np.degrees(
    np.arccos(np.clip(abs(c) / norm, 0, 1))
)

if angle > 20:
    raise RuntimeError(
        "Invalid ground plane: excessive tilt."
    )

# Separate ground and non-ground
distances = np.abs(
    points @ normal + d
) / norm

ground_mask = distances <= 0.20

ground = points[ground_mask]
non_ground = points[~ground_mask]

elapsed = (perf_counter() - start) * 1000

ground_percent = len(ground) / len(points) * 100

# Create colored point clouds
def make_cloud(data, color):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(data)
    cloud.paint_uniform_color(color)
    return cloud

ground_cloud = make_cloud(
    ground, [0.1, 0.9, 0.3]
)

non_ground_cloud = make_cloud(
    non_ground, [1.0, 0.45, 0.05]
)

combined = ground_cloud + non_ground_cloud

# Save outputs
np.save(OUTPUT / "ground_points.npy", ground)
np.save(OUTPUT / "non_ground_points.npy", non_ground)

for name, cloud in [
    ("ground_points", ground_cloud),
    ("non_ground_points", non_ground_cloud),
    ("segmented_cloud", combined)
]:
    if not o3d.io.write_point_cloud(
        str(OUTPUT / f"{name}.ply"), cloud
    ):
        raise IOError(f"Failed to save {name}")

report = {
    "step": 37,
    "frame_id": FRAME,
    "total_points": len(points),
    "ground_points": len(ground),
    "non_ground_points": len(non_ground),
    "ground_percentage": float(ground_percent),
    "ground_plane_angle": float(angle),
    "plane_coefficients": plane.tolist(),
    "processing_time_ms": elapsed
}

with open(
    OUTPUT / "segmentation_report.json",
    "w"
) as f:
    json.dump(report, f, indent=4)

print("=" * 60)
print("ROADVISION AI - GROUND SEGMENTATION")
print("=" * 60)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutputs saved:", OUTPUT)

# Comparison dashboard
plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 9),
    layout="constrained"
)

fig.patch.set_facecolor("#0b1220")

fig.suptitle(
    "ROADVISION AI | Automatic Ground Segmentation",
    fontsize=20,
    fontweight="bold",
    color="#38bdf8"
)

limit = np.abs(points[:, :2]).max()

datasets = [
    (points, "#38bdf8", "01 | Optimized Cloud"),
    (ground, "#22c55e", "02 | Estimated Ground"),
    (non_ground, "#f97316", "03 | Non-Ground")
]

for ax, (data, color, title) in zip(
    axes.flat[:3], datasets
):
    ax.scatter(
        -data[:, 1],
        data[:, 0],
        s=0.8,
        c=color
    )

    ax.set_title(f"{title}\n{len(data):,} points")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("Lateral distance (m)")
    ax.set_ylabel("Forward distance (m)")
    ax.grid(alpha=0.15)

ax = axes[1, 1]

ax.scatter(
    ground[:, 0], ground[:, 2],
    s=1, c="#22c55e", label="Ground"
)

ax.scatter(
    non_ground[:, 0], non_ground[:, 2],
    s=1, c="#f97316", label="Non-ground"
)

ax.set_title("04 | Elevation Separation")
ax.set_xlabel("Forward distance (m)")
ax.set_ylabel("Height (m)")
ax.legend()
ax.grid(alpha=0.15)

fig.savefig(
    OUTPUT / "ground_segmentation.png",
    dpi=180
)

plt.show()
plt.close(fig)

# Interactive 3D viewer
from roadvision_viewer import show_cloud_modes

show_cloud_modes(
    {
        "0": ("Combined cloud", combined),
        "G": ("Ground only", ground_cloud),
        "N": ("Non-ground only", non_ground_cloud)
    },
    "RoadVision AI | Ground Segmentation"
)

print("STEP 37 EXECUTION FINISHED")