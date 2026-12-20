from pathlib import Path
import time
import json
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# ROADVISION AI
# STEP 42 - COORDINATE TRANSFORMATION
# ==========================================

start = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

CALIB = ROOT / "data/kitti_raw/2011_09_26"

DRIVE = CALIB / "2011_09_26_drive_0005_sync"

LIDAR = DRIVE / "velodyne_points/data"

OUTPUT = ROOT / "outputs/coordinate_transformation"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. LOAD LIDAR FRAME
# ==========================================

files = sorted(LIDAR.glob("*.bin"))

if not files:
    raise FileNotFoundError("LiDAR files not found")

frame = files[0]

raw = np.fromfile(
    frame,
    dtype=np.float32
)

if raw.size == 0 or raw.size % 4 != 0:
    raise ValueError("Invalid LiDAR frame")

points = raw.reshape(-1, 4)

points = points[
    np.isfinite(points).all(axis=1)
]

if len(points) == 0:
    raise ValueError("No valid points")

xyz = points[:, :3].astype(np.float64)

intensity = points[:, 3]

# ==========================================
# 2. READ CALIBRATION FILES
# ==========================================

def read_calibration(path):

    result = {}

    for line in path.read_text().splitlines():

        if ":" not in line:
            continue

        key, values = line.split(":", 1)

        try:

            result[key.strip()] = np.array(
                [float(v) for v in values.split()]
            )

        except ValueError:
            continue

    return result


cam = read_calibration(
    CALIB / "calib_cam_to_cam.txt"
)

velo = read_calibration(
    CALIB / "calib_velo_to_cam.txt"
)

rotation = velo["R"].reshape(3, 3)

translation = velo["T"].reshape(3)

rectification = cam[
    "R_rect_00"
].reshape(3, 3)

P2 = cam["P_rect_02"].reshape(3, 4)

# ==========================================
# 3. TRANSFORMATION MATRICES
# ==========================================

T_velo_cam = np.eye(4)

T_velo_cam[:3, :3] = rotation
T_velo_cam[:3, 3] = translation

R_rect = np.eye(4)

R_rect[:3, :3] = rectification

T_velo_rect0 = R_rect @ T_velo_cam

# Rectified camera 02 offset

K = P2[:, :3]

camera_offset = np.linalg.solve(
    K, P2[:, 3]
)

T_rect0_cam2 = np.eye(4)

T_rect0_cam2[:3, 3] = camera_offset

T_velo_cam2 = (
    T_rect0_cam2 @ T_velo_rect0
)

T_cam2_velo = np.linalg.inv(
    T_velo_cam2
)

# ==========================================
# 4. HOMOGENEOUS COORDINATES
# ==========================================

homogeneous = np.column_stack([
    xyz,
    np.ones(len(xyz))
])

rect0_points = (
    homogeneous @ T_velo_rect0.T
)

camera_points_h = (
    homogeneous @ T_velo_cam2.T
)

camera_points = camera_points_h[:, :3]

# ==========================================
# 5. INVERSE TRANSFORMATION VALIDATION
# ==========================================

reconstructed = (
    camera_points_h @ T_cam2_velo.T
)[:, :3]

errors = np.linalg.norm(
    xyz - reconstructed,
    axis=1
)

mean_error = float(errors.mean())
max_error = float(errors.max())

rmse = float(
    np.sqrt(np.mean(errors ** 2))
)

rotation_error = float(
    np.linalg.norm(
        rotation.T @ rotation - np.eye(3)
    )
)

rectification_error = float(
    np.linalg.norm(
        rectification.T @ rectification -
        np.eye(3)
    )
)

determinant = float(
    np.linalg.det(rotation)
)

# ==========================================
# 6. PROJECTION CONSISTENCY CHECK
# ==========================================

direct_projection = (
    rect0_points @ P2.T
)

camera_projection = (
    camera_points @ K.T
)

valid = (
    (direct_projection[:, 2] > 0.1) &
    (camera_projection[:, 2] > 0.1)
)

if not np.any(valid):
    raise ValueError("No positive-depth points")

uv_direct = (
    direct_projection[valid, :2] /
    direct_projection[valid, 2, None]
)

uv_camera = (
    camera_projection[valid, :2] /
    camera_projection[valid, 2, None]
)

pixel_errors = np.linalg.norm(
    uv_direct - uv_camera,
    axis=1
)

pixel_error = float(
    pixel_errors.max()
)

rotation_valid = (
    rotation_error < 1e-4 and
    rectification_error < 1e-4 and
    abs(determinant - 1) < 1e-4
)

validation_passed = bool(
    max_error < 1e-5 and
    pixel_error < 1e-4 and
    rotation_valid
)

elapsed = (
    time.perf_counter() - start
) * 1000

# ==========================================
# 7. SAVE TRANSFORMED COORDINATES
# ==========================================

np.savez_compressed(
    OUTPUT / "transformed_points.npz",
    lidar_xyz=xyz,
    rectified_camera0_xyz=rect0_points[:, :3],
    rectified_camera2_xyz=camera_points,
    intensity=intensity
)

np.save(
    OUTPUT / "lidar_to_camera_matrix.npy",
    T_velo_cam2
)

np.save(
    OUTPUT / "camera_to_lidar_matrix.npy",
    T_cam2_velo
)

sample_indices = np.linspace(
    0,
    len(xyz) - 1,
    min(1000, len(xyz)),
    dtype=int
)

sample = np.column_stack([
    xyz[sample_indices],
    camera_points[sample_indices],
    errors[sample_indices]
])

np.savetxt(
    OUTPUT / "coordinate_samples.csv",
    sample,
    delimiter=",",
    header=(
        "lidar_x,lidar_y,lidar_z,"
        "camera_x,camera_y,camera_z,"
        "reconstruction_error_m"
    ),
    comments="",
    fmt="%.9f"
)

# ==========================================
# 8. VISUALIZATION
# ==========================================

x, y, z = xyz.T

roi = (
    (x > 0) &
    (x <= 45) &
    (np.abs(y) <= 15) &
    (z >= -3) &
    (z <= 5)
)

indices = np.flatnonzero(roi)

if len(indices) == 0:
    indices = np.arange(len(xyz))

rng = np.random.default_rng(42)

indices = rng.choice(
    indices,
    size=min(30000, len(indices)),
    replace=False
)

lidar_view = xyz[indices]

camera_view = camera_points[indices]

colors = np.linalg.norm(
    lidar_view,
    axis=1
)

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(16, 10),
    facecolor="#0b111a"
)

ax1 = fig.add_subplot(221, projection="3d")
ax2 = fig.add_subplot(222, projection="3d")
ax3 = fig.add_subplot(223)
ax4 = fig.add_subplot(224)

fig.suptitle(
    "RoadVision AI | Coordinate Transformation",
    fontsize=20,
    fontweight="bold"
)

# LiDAR 3D coordinates

ax1.scatter(
    lidar_view[:, 0],
    lidar_view[:, 1],
    lidar_view[:, 2],
    c=colors,
    cmap="turbo",
    s=1,
    depthshade=False
)

ax1.set_title("LiDAR Coordinate System")

ax1.set_xlabel("X - Forward (m)")
ax1.set_ylabel("Y - Left (m)")
ax1.set_zlabel("Z - Up (m)")

ax1.set_box_aspect((2, 1.5, 0.5))

ax1.view_init(
    elev=28,
    azim=-65
)

# Camera 3D coordinates
# Display -Y as upward for visualization

ax2.scatter(
    camera_view[:, 0],
    camera_view[:, 2],
    -camera_view[:, 1],
    c=colors,
    cmap="turbo",
    s=1,
    depthshade=False
)

ax2.set_title("Rectified Camera 02 Coordinates")

ax2.set_xlabel("X - Right (m)")
ax2.set_ylabel("Z - Forward (m)")
ax2.set_zlabel("-Y - Up (m)")

ax2.set_box_aspect((1.5, 2, 0.5))

ax2.view_init(
    elev=28,
    azim=-65
)

# LiDAR bird's-eye view

ax3.scatter(
    -lidar_view[:, 1],
    lidar_view[:, 0],
    c=colors,
    cmap="turbo",
    s=1
)

ax3.set_title("LiDAR Bird's-eye View")

ax3.set_xlabel("Right (-Y), meters")
ax3.set_ylabel("Forward (X), meters")

ax3.set_aspect("equal")
ax3.grid(alpha=0.15)

# Camera bird's-eye view

ax4.scatter(
    camera_view[:, 0],
    camera_view[:, 2],
    c=colors,
    cmap="turbo",
    s=1
)

ax4.set_title("Camera Bird's-eye View")

ax4.set_xlabel("Right (X), meters")
ax4.set_ylabel("Forward (Z), meters")

ax4.set_aspect("equal")
ax4.grid(alpha=0.15)

for ax in [ax1, ax2, ax3, ax4]:

    ax.set_facecolor("#111c29")

status = (
    "VALIDATION PASSED"
    if validation_passed
    else "VALIDATION FAILED"
)

fig.text(
    0.5,
    0.025,
    f"{status} | "
    f"Points: {len(xyz):,} | "
    f"Round-trip RMSE: {rmse:.2e} m | "
    f"Projection difference: {pixel_error:.2e} px",
    ha="center",
    fontsize=12,
    color=(
        "#70ffb0"
        if validation_passed
        else "#ff756e"
    )
)

plt.tight_layout(
    rect=[0, 0.06, 1, 0.94]
)

fig.savefig(
    OUTPUT / "transformation_dashboard.png",
    dpi=200,
    facecolor=fig.get_facecolor()
)

# ==========================================
# 9. REPORT
# ==========================================

summary = {
    "project": "RoadVision AI",
    "step": 42,
    "frame": frame.name,
    "total_points": len(xyz),
    "transformed_points": len(camera_points),
    "positive_depth_points": int(valid.sum()),
    "mean_reconstruction_error_m": mean_error,
    "max_reconstruction_error_m": max_error,
    "rmse_m": rmse,
    "rotation_determinant": determinant,
    "rotation_orthogonality_error": rotation_error,
    "rectification_error": rectification_error,
    "max_projection_difference_px": pixel_error,
    "validation_passed": validation_passed,
    "processing_ms": round(elapsed, 2),
    "lidar_to_camera_matrix": T_velo_cam2.tolist(),
    "camera_to_lidar_matrix": T_cam2_velo.tolist(),
    "validation_type": "Numerical consistency"
}

(OUTPUT / "transformation_report.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n========== ROADVISION AI ==========")

print("Step 42 - Coordinate Transformation")
print("Frame:", frame.name)
print("Input points:", len(xyz))
print("Transformed points:", len(camera_points))

print("\nLiDAR to Camera Matrix:")

print(T_velo_cam2)

print("\n========== VALIDATION ==========")

print("Rotation determinant:", determinant)

print("Mean reconstruction error:", mean_error)

print("RMSE:", rmse)

print("Projection difference:", pixel_error)

print("Status:", status)

print("Processing time:", round(elapsed, 2), "ms")

print("\nOutput folder:", OUTPUT)

plt.show()
plt.close(fig)

print("\nStep 42 execution finished.")