from pathlib import Path
from time import perf_counter
import csv
import json

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FRAME = "0000000000"

INPUT = ROOT / "outputs" / "ground_segmentation" / FRAME
OUTPUT = ROOT / "outputs" / "obstacle_clustering" / FRAME

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load Step 37 outputs
ground = np.load(INPUT / "ground_points.npy")
non_ground = np.load(INPUT / "non_ground_points.npy")

non_ground = non_ground[
    np.isfinite(non_ground).all(axis=1)
]

# Select front region
x, y, z = non_ground.T

mask = (
    (x > 0) &
    (x <= 45) &
    (np.abs(y) <= 15) &
    (z >= -2.5) &
    (z <= 4)
)

points = non_ground[mask]

if len(points) < 10:
    raise ValueError("Insufficient obstacle points.")

cloud = o3d.geometry.PointCloud()
cloud.points = o3d.utility.Vector3dVector(points)

# DBSCAN clustering
EPS = 0.45
MIN_POINTS = 10

start = perf_counter()

labels = np.asarray(
    cloud.cluster_dbscan(
        eps=EPS,
        min_points=MIN_POINTS,
        print_progress=True
    )
)

elapsed = (perf_counter() - start) * 1000

cluster_ids = np.unique(labels[labels >= 0])
cluster_count = len(cluster_ids)

# Assign unique cluster colors
rng = np.random.default_rng(42)

colors = np.full(
    (len(points), 3), 0.35
)

records = []

for cluster_id in cluster_ids:

    selected = labels == cluster_id
    cluster = points[selected]

    color = rng.uniform(0.25, 1.0, 3)
    colors[selected] = color

    center = cluster.mean(axis=0)

    minimum = cluster.min(axis=0)
    maximum = cluster.max(axis=0)

    length, width, height = maximum - minimum

    distance = np.linalg.norm(center[:2])

    records.append({
        "cluster_id": int(cluster_id),
        "point_count": int(len(cluster)),
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "center_z": float(center[2]),
        "distance_m": float(distance),
        "length_m": float(length),
        "width_m": float(width),
        "height_m": float(height)
    })

cloud.colors = o3d.utility.Vector3dVector(colors)

# Sort clusters by distance
records.sort(key=lambda r: r["distance_m"])

noise_count = int(np.sum(labels == -1))
clustered_count = int(np.sum(labels >= 0))

report = {
    "step": 38,
    "frame_id": FRAME,
    "input_non_ground_points": len(non_ground),
    "front_roi_points": len(points),
    "clusters": cluster_count,
    "clustered_points": clustered_count,
    "unclustered_points": noise_count,
    "clustered_percentage": (
        clustered_count / len(points) * 100
    ),
    "eps_m": EPS,
    "min_points": MIN_POINTS,
    "clustering_time_ms": elapsed
}

# Save numerical outputs
np.save(OUTPUT / "obstacle_points.npy", points)
np.save(OUTPUT / "cluster_labels.npy", labels)
np.save(OUTPUT / "cluster_colors.npy", colors)

if not o3d.io.write_point_cloud(
    str(OUTPUT / "clustered_cloud.ply"), cloud
):
    raise IOError("Unable to save clustered cloud.")

with open(
    OUTPUT / "clustering_report.json", "w"
) as f:
    json.dump(report, f, indent=4)

fields = [
    "cluster_id",
    "point_count",
    "center_x",
    "center_y",
    "center_z",
    "distance_m",
    "length_m",
    "width_m",
    "height_m"
]

with open(
    OUTPUT / "obstacle_clusters.csv",
    "w",
    newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

# Terminal report
print("=" * 65)
print("ROADVISION AI - OBSTACLE CLUSTERING")
print("=" * 65)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nNEAREST CLUSTERS")

for record in records[:10]:
    print(
        f"Cluster {record['cluster_id']} | "
        f"Distance: {record['distance_m']:.2f} m | "
        f"Points: {record['point_count']}"
    )

print("\nOutputs saved:", OUTPUT)

# Analysis dashboard
plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 9),
    layout="constrained"
)

fig.patch.set_facecolor("#0b1220")

fig.suptitle(
    "ROADVISION AI | LiDAR Obstacle Intelligence",
    fontsize=20,
    fontweight="bold",
    color="#38bdf8"
)

ax = axes[0, 0]

ax.scatter(
    -points[:, 1],
    points[:, 0],
    s=2,
    c="#38bdf8"
)

ax.set_title("01 | Front Non-Ground Points")

ax = axes[0, 1]

ax.scatter(
    -points[:, 1],
    points[:, 0],
    s=3,
    c=colors
)

ax.set_title(
    f"02 | DBSCAN Clusters: {cluster_count}"
)

for ax in axes[0]:
    ax.set_xlim(-15, 15)
    ax.set_ylim(0, 45)
    ax.set_aspect("equal")
    ax.set_xlabel("Lateral distance (m)")
    ax.set_ylabel("Forward distance (m)")
    ax.grid(alpha=0.15)

# Elevation view
ax = axes[1, 0]

ax.scatter(
    points[:, 0],
    points[:, 2],
    c=colors,
    s=3
)

ax.set_title("03 | Cluster Elevation")
ax.set_xlabel("Forward distance (m)")
ax.set_ylabel("Height (m)")
ax.grid(alpha=0.15)

# Nearest cluster distances
ax = axes[1, 1]

nearest = records[:10]

if nearest:
    names = [
        f"C{r['cluster_id']}" for r in nearest
    ]

    distances = [
        r["distance_m"] for r in nearest
    ]

    ax.barh(
        names,
        distances,
        color="#38bdf8"
    )

    ax.invert_yaxis()

else:
    ax.text(
        0.5, 0.5,
        "No clusters detected",
        ha="center",
        va="center",
        transform=ax.transAxes
    )

ax.set_title("04 | Nearest Cluster Distances")
ax.set_xlabel("Centroid distance (m)")
ax.grid(axis="x", alpha=0.15)

fig.savefig(
    OUTPUT / "clustering_dashboard.png",
    dpi=180
)

plt.show()
plt.close(fig)

# Interactive 3D viewer
ground_cloud = o3d.geometry.PointCloud()

gx, gy, gz = ground.T

ground_roi = ground[
    (gx >= 0) &
    (gx <= 45) &
    (np.abs(gy) <= 15)
]

ground_cloud.points = (
    o3d.utility.Vector3dVector(ground_roi)
)

ground_cloud.paint_uniform_color(
    [0.18, 0.22, 0.28]
)

combined = ground_cloud + cloud

from roadvision_viewer import show_cloud_modes

show_cloud_modes(
    {
        "0": ("Ground + clusters", combined),
        "C": ("Clusters only", cloud)
    },
    "RoadVision AI | Obstacle Clustering"
)

print("STEP 38 EXECUTION FINISHED")