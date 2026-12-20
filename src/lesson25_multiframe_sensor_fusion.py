from pathlib import Path
import csv
import json
import time
import cv2
import numpy as np
import open3d as o3d
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# ==========================================
# ROADVISION AI
# STEP 41 - MULTI-FRAME SENSOR FUSION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

CALIB = ROOT / "data/kitti_raw/2011_09_26"
DRIVE = CALIB / "2011_09_26_drive_0005_sync"

CAMERA = DRIVE / "image_02/data"
LIDAR = DRIVE / "velodyne_points/data"

OUTPUT = ROOT / "outputs/multiframe_sensor_fusion"
FRAMES = OUTPUT / "frames"

OUTPUT.mkdir(parents=True, exist_ok=True)
FRAMES.mkdir(parents=True, exist_ok=True)

FPS = 10
VOXEL_SIZE = 0.10

# ==========================================
# 1. SYNCHRONIZE CAMERA AND LIDAR FRAMES
# ==========================================

camera_files = {
    p.stem: p for p in CAMERA.glob("*.png")
}

lidar_files = {
    p.stem: p for p in LIDAR.glob("*.bin")
}

frame_ids = sorted(
    camera_files.keys() & lidar_files.keys()
)

if not frame_ids:
    raise FileNotFoundError(
        "Matching camera and LiDAR frames not found."
    )

print("Camera frames:", len(camera_files))
print("LiDAR frames:", len(lidar_files))
print("Matched frames:", len(frame_ids))

# ==========================================
# 2. CAMERA CALIBRATION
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

P2 = cam["P_rect_02"].reshape(3, 4)

R_RECT = np.eye(4)

R_RECT[:3, :3] = cam[
    "R_rect_00"
].reshape(3, 3)

T = np.eye(4)

T[:3, :3] = velo["R"].reshape(3, 3)
T[:3, 3] = velo["T"].reshape(3)

TRANSFORM = P2 @ R_RECT @ T

# ==========================================
# 3. POINT CLOUD PROCESSING
# ==========================================

def process_cloud(path):

    raw = np.fromfile(
        path,
        dtype=np.float32
    )

    if raw.size == 0 or raw.size % 4 != 0:
        raise ValueError("Invalid LiDAR frame")

    points = raw.reshape(-1, 4)

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    xyz = points[:, :3]

    if len(xyz) < 21:
        raise ValueError("Insufficient LiDAR points")

    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        xyz.astype(np.float64)
    )

    filtered, _ = cloud.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0
    )

    down = filtered.voxel_down_sample(
        VOXEL_SIZE
    )

    down_xyz = np.asarray(down.points)

    if len(down_xyz) < 3:
        raise ValueError("Insufficient filtered points")

    x, y, z = down_xyz.T

    # Ground-plane candidates

    mask = (
        (np.abs(x) <= 40) &
        (np.abs(y) <= 20) &
        (z >= -3.0) &
        (z <= -0.8)
    )

    candidates = down.select_by_index(
        np.flatnonzero(mask).tolist()
    )

    if len(candidates.points) < 3:
        raise ValueError("Ground candidates insufficient")

    plane, _ = candidates.segment_plane(
        distance_threshold=0.15,
        ransac_n=3,
        num_iterations=1500
    )

    normal = np.asarray(plane[:3])
    magnitude = np.linalg.norm(normal)

    if magnitude < 1e-8:
        raise ValueError("Invalid ground plane")

    angle = np.degrees(
        np.arccos(
            np.clip(
                abs(normal[2]) / magnitude,
                0, 1
            )
        )
    )

    if angle > 20:
        raise ValueError("Uncertain ground plane")

    distance = np.abs(
        down_xyz @ normal + plane[3]
    ) / magnitude

    ground_mask = distance <= 0.20

    ground = down_xyz[ground_mask]
    obstacles = down_xyz[~ground_mask]

    # Front ROI

    ox, oy, oz = obstacles.T

    roi_mask = (
        (ox > 0) &
        (ox <= 45) &
        (np.abs(oy) <= 15) &
        (oz >= -2.5) &
        (oz <= 4.0)
    )

    roi = obstacles[roi_mask]

    roi_cloud = o3d.geometry.PointCloud()

    roi_cloud.points = (
        o3d.utility.Vector3dVector(roi)
    )

    if len(roi) >= 10:

        labels = np.asarray(
            roi_cloud.cluster_dbscan(
                eps=0.45,
                min_points=10,
                print_progress=False
            )
        )

    else:

        labels = np.full(
            len(roi), -1, dtype=int
        )

    clusters = []

    for label in np.unique(labels):

        if label == -1:
            continue

        cluster = roi[labels == label]

        if len(cluster) >= 10:
            clusters.append(cluster)

    return {
        "raw": len(xyz),
        "filtered": len(filtered.points),
        "downsampled": len(down_xyz),
        "ground": len(ground),
        "non_ground": len(obstacles),
        "points": down_xyz,
        "clusters": clusters
    }


# ==========================================
# 4. GROUND-ALIGNED 3D BOUNDING BOX
# ==========================================

SIGNS = np.array([
    [-1, -1, -1],
    [-1, -1,  1],
    [-1,  1, -1],
    [-1,  1,  1],
    [ 1, -1, -1],
    [ 1, -1,  1],
    [ 1,  1, -1],
    [ 1,  1,  1]
])

EDGES = [
    (i, j)
    for i in range(8)
    for j in range(i + 1, 8)
    if np.count_nonzero(
        SIGNS[i] != SIGNS[j]
    ) == 1
]


def bounding_box(points):

    centered = (
        points[:, :2] -
        points[:, :2].mean(axis=0)
    )

    covariance = np.cov(centered.T)

    values, vectors = np.linalg.eigh(
        covariance
    )

    direction = vectors[:, np.argmax(values)]

    yaw = np.arctan2(
        direction[1], direction[0]
    )

    c = np.cos(yaw)
    s = np.sin(yaw)

    rotation = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])

    local = points @ rotation

    minimum = local.min(axis=0)
    maximum = local.max(axis=0)

    extent = np.maximum(
        maximum - minimum,
        0.05
    )

    center = rotation @ (
        (minimum + maximum) / 2
    )

    corners = (
        SIGNS * (extent / 2)
    ) @ rotation.T + center

    return center, extent, corners


# ==========================================
# 5. LIDAR TO CAMERA PROJECTION
# ==========================================

def project_points(points):

    homogeneous = np.column_stack([
        points,
        np.ones(len(points))
    ])

    projected = homogeneous @ TRANSFORM.T

    depth = projected[:, 2]

    uv = np.full(
        (len(points), 2),
        np.nan
    )

    valid = depth > 0.1

    uv[valid] = (
        projected[valid, :2] /
        depth[valid, None]
    )

    return uv, depth


def create_fusion(image, result, frame_id):

    h, w = image.shape[:2]

    overlay = image.copy()

    uv, depth = project_points(
        result["points"]
    )

    visible = (
        (depth > 0.1) &
        (uv[:, 0] >= 0) &
        (uv[:, 0] < w) &
        (uv[:, 1] >= 0) &
        (uv[:, 1] < h)
    )

    pixels = uv[visible].astype(int)
    distances = depth[visible]

    intensity = (
        255 * (
            1 - np.clip(
                distances / 60.0, 0, 1
            )
        )
    ).astype(np.uint8)

    colors = cv2.applyColorMap(
        intensity.reshape(-1, 1),
        cv2.COLORMAP_TURBO
    ).reshape(-1, 3) if len(intensity) else []

    order = np.argsort(distances)[::-1]

    for i in order:

        cv2.circle(
            overlay,
            tuple(pixels[i]),
            1,
            tuple(map(int, colors[i])),
            -1
        )

    fused = cv2.addWeighted(
        image, 0.45,
        overlay, 0.55,
        0
    )

    box_count = 0
    box_records = []
    label_candidates = []

    for cluster_id, cluster in enumerate(
        result["clusters"], start=1
    ):

        center, extent, corners = bounding_box(
            cluster
        )

        corners_uv, corners_depth = (
            project_points(corners)
        )

        distance = np.linalg.norm(center[:2])

        drawn = False

        if np.all(corners_depth > 0.1):

            for a, b in EDGES:

                p1 = tuple(
                    np.clip(
                        corners_uv[a],
                        -1000000, 1000000
                    ).astype(int)
                )

                p2 = tuple(
                    np.clip(
                        corners_uv[b],
                        -1000000, 1000000
                    ).astype(int)
                )

                ok, p1, p2 = cv2.clipLine(
                    (0, 0, w, h), p1, p2
                )

                if ok:

                    cv2.line(
                        fused,
                        p1,
                        p2,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA
                    )

                    drawn = True

        if drawn:

            box_count += 1

            lx = int(
                np.clip(
                    corners_uv[:, 0].min(),
                    0, w - 1
                )
            )

            ly = int(
                np.clip(
                    corners_uv[:, 1].min(),
                    0, h - 1
                )
            )

            label_candidates.append(
                (distance, cluster_id, lx, ly)
            )

        box_records.append({
            "frame": frame_id,
            "cluster_id": cluster_id,
            "points": len(cluster),
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "center_z": float(center[2]),
            "length": float(extent[0]),
            "width": float(extent[1]),
            "height": float(extent[2]),
            "distance_m": float(distance),
            "projected": drawn
        })

    # Label nearest candidates only
    # Avoid overlapping labels

    occupied = []

    for distance, cid, lx, ly in sorted(
        label_candidates
    ):

        if len(occupied) >= 5:
            break

        text = f"C{cid:02d} | {distance:.1f}m"

        (tw, th), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            1
        )

        lx = max(0, min(lx, w - tw - 8))
        ly = max(th + 8, ly)

        rect = (
            lx, ly - th - 6,
            lx + tw + 6, ly + 4
        )

        overlap = any(
            rect[0] < r[2] and
            rect[2] > r[0] and
            rect[1] < r[3] and
            rect[3] > r[1]
            for r in occupied
        )

        if overlap:
            continue

        occupied.append(rect)

        cv2.rectangle(
            fused,
            (rect[0], rect[1]),
            (rect[2], rect[3]),
            (15, 20, 30),
            -1
        )

        cv2.putText(
            fused, text,
            (lx + 3, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return (
        fused,
        len(pixels),
        box_count,
        box_records
    )


# ==========================================
# 6. PROFESSIONAL VIDEO FRAME
# ==========================================

def create_dashboard(
    image, frame_id, index, result,
    visible, boxes, elapsed
):

    h, w = image.shape[:2]

    canvas = np.full(
        (h + 105, w, 3),
        (20, 15, 12),
        dtype=np.uint8
    )

    canvas[50:50 + h] = image

    cv2.putText(
        canvas,
        "ROADVISION AI | CAMERA-LIDAR FUSION",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    text = (
        f"Frame: {index}/{len(frame_ids)}"
        f"  |  ID: {frame_id}"
        f"  |  Clusters: {len(result['clusters'])}"
        f"  |  Projected boxes: {boxes}"
    )

    cv2.putText(
        canvas,
        text,
        (15, h + 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (80, 255, 180),
        1,
        cv2.LINE_AA
    )

    text2 = (
        f"LiDAR pixels: {visible}"
        f"  |  Compute: {elapsed:.1f} ms"
        f"  |  Geometric candidates, not classified objects"
    )

    cv2.putText(
        canvas,
        text2,
        (15, h + 93),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (215, 215, 215),
        1,
        cv2.LINE_AA
    )

    ch, cw = canvas.shape[:2]

    # Even dimensions for MP4 codec

    canvas = cv2.copyMakeBorder(
        canvas,
        0, ch % 2,
        0, cw % 2,
        cv2.BORDER_CONSTANT,
        value=(20, 15, 12)
    )

    return canvas


# ==========================================
# 7. PROCESS ALL MATCHED FRAMES
# ==========================================

video_path = OUTPUT / "fusion_video.mp4"

writer = None

saved_frames = []
metrics = []
cluster_metrics = []

total_start = time.perf_counter()

print("\nProcessing all synchronized frames...\n")

try:

    for index, frame_id in enumerate(
        frame_ids, start=1
    ):

        start = time.perf_counter()

        try:

            image = cv2.imread(
                str(camera_files[frame_id])
            )

            if image is None:
                raise ValueError("Camera image unreadable")

            result = process_cloud(
                lidar_files[frame_id]
            )

            fused, visible, boxes, records = (
                create_fusion(
                    image,
                    result,
                    frame_id
                )
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            dashboard = create_dashboard(
                fused,
                frame_id,
                index,
                result,
                visible,
                boxes,
                elapsed
            )

        except (ValueError, OSError, RuntimeError) as error:

            print(
                f"Frame {frame_id} failed: {error}"
            )

            metrics.append({
                "frame": frame_id,
                "status": "failed",
                "error": str(error)
            })

            continue

        if writer is None:

            vh, vw = dashboard.shape[:2]

            video_size = (vw, vh)

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                FPS,
                video_size
            )

            if not writer.isOpened():

                writer.release()

                raise RuntimeError(
                    "Unable to create MP4 video"
                )

        if dashboard.shape[1::-1] != video_size:
            raise ValueError("Video frame size changed")

        frame_path = FRAMES / f"{frame_id}.jpg"

        if not cv2.imwrite(
            str(frame_path),
            dashboard,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):

            raise IOError("Frame could not be saved")

        writer.write(dashboard)

        saved_frames.append(frame_path)
        cluster_metrics.extend(records)

        metrics.append({
            "frame": frame_id,
            "status": "success",
            "raw_points": result["raw"],
            "filtered_points": result["filtered"],
            "downsampled_points": result["downsampled"],
            "ground_points": result["ground"],
            "non_ground_points": result["non_ground"],
            "clusters": len(result["clusters"]),
            "projected_points": visible,
            "projected_boxes": boxes,
            "processing_ms": round(elapsed, 2),
            "compute_fps": round(1000 / elapsed, 2),
            "error": ""
        })

        print(
            f"[{index}/{len(frame_ids)}] "
            f"Frame {frame_id} | "
            f"Clusters: {len(result['clusters'])} | "
            f"Boxes: {boxes} | "
            f"{elapsed:.1f} ms",
            flush=True
        )

finally:

    if writer is not None:
        writer.release()


if not saved_frames:
    raise RuntimeError("No successful frames")


# ==========================================
# 8. VERIFY EXPORTED VIDEO
# ==========================================

capture = cv2.VideoCapture(
    str(video_path)
)

decoded_frames = 0

try:

    while True:

        ok, _ = capture.read()

        if not ok:
            break

        decoded_frames += 1

finally:

    capture.release()


video_verified = (
    decoded_frames == len(saved_frames)
)

# ==========================================
# 9. SAVE CSV AND JSON REPORTS
# ==========================================

def save_csv(path, rows):

    if not rows:
        return

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        csv_writer.writeheader()
        csv_writer.writerows(rows)


save_csv(
    OUTPUT / "frame_metrics.csv",
    metrics
)

save_csv(
    OUTPUT / "cluster_metrics.csv",
    cluster_metrics
)

total_seconds = (
    time.perf_counter() - total_start
)

successful = [
    m for m in metrics
    if m["status"] == "success"
]

mean_ms = float(np.mean([
    m["processing_ms"]
    for m in successful
]))

summary = {
    "project": "RoadVision AI",
    "step": 41,
    "matched_frames": len(frame_ids),
    "successful_frames": len(saved_frames),
    "failed_frames": len(frame_ids) - len(saved_frames),
    "decoded_video_frames": decoded_frames,
    "video_verified": video_verified,
    "nominal_video_fps": FPS,
    "average_processing_ms": round(mean_ms, 2),
    "average_compute_fps": (
        round(1000 / mean_ms, 2)
    ),
    "total_seconds": round(total_seconds, 2),
    "video_duration_seconds": (
        round(decoded_frames / FPS, 2)
    ),
    "cluster_ids": "Per-frame IDs, not persistent tracks",
    "synchronization": "Matching frame filenames",
    "purpose": "Research prototype"
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

report = "\n".join(
    f"{key}: {value}"
    for key, value in summary.items()
)

(OUTPUT / "summary.txt").write_text(
    report,
    encoding="utf-8"
)

print("\n========== FUSION SUMMARY ==========")
print(report)
print("\nVideo saved:", video_path)

if not video_verified:
    print("WARNING: Video frame count mismatch")


# ==========================================
# 10. INTERACTIVE VIDEO PLAYER
# ==========================================

class FusionPlayer:

    def __init__(self, root):

        self.root = root
        self.index = 0
        self.playing = False
        self.timer = None

        root.title(
            "RoadVision AI - Multi-frame Fusion"
        )

        width = min(
            1250,
            root.winfo_screenwidth() - 70
        )

        height = min(
            750,
            root.winfo_screenheight() - 100
        )

        root.geometry(f"{width}x{height}")
        root.configure(bg="#0b111a")

        title = tk.Label(
            root,
            text="RoadVision AI | Sensor Fusion Player",
            bg="#0b111a",
            fg="white",
            font=("Segoe UI", 18, "bold")
        )

        title.pack(pady=10)

        self.canvas = tk.Canvas(
            root,
            bg="#111c29",
            highlightthickness=0
        )

        self.canvas.pack(
            fill="both",
            expand=True,
            padx=12
        )

        self.image_item = self.canvas.create_image(
            0, 0, anchor="center"
        )

        self.info = tk.Label(
            root,
            bg="#0b111a",
            fg="#7dffbf",
            font=("Segoe UI", 11)
        )

        self.info.pack(pady=5)

        self.slider = tk.Scale(
            root,
            from_=0,
            to=len(saved_frames) - 1,
            orient="horizontal",
            showvalue=False,
            command=self.seek,
            bg="#0b111a",
            fg="white",
            highlightthickness=0
        )

        self.slider.pack(
            fill="x",
            padx=25
        )

        controls = tk.Frame(
            root,
            bg="#0b111a"
        )

        controls.pack(pady=12)

        buttons = [
            ("Previous", self.previous),
            ("Play", self.play),
            ("Pause", self.pause),
            ("Next", self.next),
            ("Restart", self.restart),
            ("Close", self.close)
        ]

        for text, action in buttons:

            ttk.Button(
                controls,
                text=text,
                command=action
            ).pack(
                side="left",
                padx=5
            )

        root.bind(
            "<space>",
            lambda event: self.toggle()
        )

        root.bind(
            "<Left>",
            lambda event: self.previous()
        )

        root.bind(
            "<Right>",
            lambda event: self.next()
        )

        root.bind(
            "<Escape>",
            lambda event: self.close()
        )

        root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.canvas.bind(
            "<Configure>",
            lambda event: self.render()
        )

        root.update_idletasks()

        self.show(0)

    def render(self):

        with Image.open(
            saved_frames[self.index]
        ) as source:

            image = source.copy()

        w = max(
            self.canvas.winfo_width(), 10
        )

        h = max(
            self.canvas.winfo_height(), 10
        )

        image.thumbnail(
            (w, h),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(
            image
        )

        self.canvas.itemconfigure(
            self.image_item,
            image=self.photo
        )

        self.canvas.coords(
            self.image_item,
            w // 2, h // 2
        )

    def show(self, index):

        self.index = max(
            0,
            min(index, len(saved_frames) - 1)
        )

        self.slider.set(self.index)

        self.render()

        self.info.config(
            text=(
                f"Frame {self.index + 1} / "
                f"{len(saved_frames)}"
                f"  |  ID: "
                f"{saved_frames[self.index].stem}"
                f"  |  "
                f"{'Playing' if self.playing else 'Paused'}"
            )
        )

    def seek(self, value):

        index = int(float(value))

        if index != self.index:

            self.pause()
            self.show(index)

    def play(self):

        if self.playing:
            return

        self.playing = True

        if self.index == len(saved_frames) - 1:
            self.show(0)

        self.tick()

    def tick(self):

        self.timer = None

        if not self.playing:
            return

        if self.index >= len(saved_frames) - 1:

            self.pause()
            return

        self.show(self.index + 1)

        self.timer = self.root.after(
            int(1000 / FPS),
            self.tick
        )

    def pause(self):

        self.playing = False

        if self.timer is not None:

            self.root.after_cancel(
                self.timer
            )

            self.timer = None

        self.info.config(
            text=(
                f"Frame {self.index + 1} / "
                f"{len(saved_frames)} | Paused"
            )
        )

    def toggle(self):

        if self.playing:
            self.pause()
        else:
            self.play()

    def previous(self):

        self.pause()
        self.show(self.index - 1)

    def next(self):

        self.pause()
        self.show(self.index + 1)

    def restart(self):

        self.pause()
        self.show(0)

    def close(self):

        self.pause()
        self.root.destroy()


print("\nOpening interactive fusion player...")

root = tk.Tk()

app = FusionPlayer(root)

root.mainloop()

print("\nStep 41 execution finished.")