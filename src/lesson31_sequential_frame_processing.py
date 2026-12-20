import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


# ======================================================
# ROADVISION AI - STEP 47
# SEQUENTIAL CAMERA-LIDAR PERCEPTION
# ======================================================

ROOT = Path(__file__).resolve().parents[1]

CALIB = ROOT / "data" / "kitti_raw" / "2011_09_26"

DRIVE = CALIB / "2011_09_26_drive_0005_sync"

OUTPUT = ROOT / "outputs" / "sequential_perception"

FPS = 10

camera_files = {
    p.stem: p for p in
    (DRIVE / "image_02" / "data").glob("*.png")
}

lidar_files = {
    p.stem: p for p in
    (DRIVE / "velodyne_points" / "data").glob("*.bin")
}

frame_ids = sorted(
    camera_files.keys() & lidar_files.keys()
)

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
    "supported": (90, 235, 90),
    "provisional": (30, 170, 255),
    "unavailable": (165, 165, 165),
    "person": (40, 185, 255),
    "bicycle": (255, 200, 30),
    "car": (60, 240, 80),
    "motorcycle": (230, 80, 230),
    "bus": (255, 120, 35),
    "truck": (255, 180, 75),
    "traffic light": (55, 55, 255),
    "stop sign": (55, 55, 255)
}


# ======================================================
# DATASET VALIDATION
# ======================================================

def validate_sequence():

    if not frame_ids:
        raise FileNotFoundError(
            f"No matching frames found in {DRIVE}"
        )

    if camera_files.keys() != lidar_files.keys():
        raise RuntimeError(
            "Camera and LiDAR filenames do not match."
        )


# ======================================================
# LOAD LIDAR
# ======================================================

def load_cloud(frame_id):

    raw = np.fromfile(
        lidar_files[frame_id],
        dtype=np.float32
    )

    if raw.size % 4 != 0:
        raise ValueError(
            f"Invalid LiDAR frame: {frame_id}"
        )

    xyz = raw.reshape(-1, 4)[:, :3]

    return xyz[np.isfinite(xyz).all(axis=1)]


# ======================================================
# LOAD CALIBRATION
# ======================================================

def load_calibration():

    transform = np.load(
        ROOT / "outputs" /
        "coordinate_transformation" /
        "lidar_to_camera_matrix.npy",
        allow_pickle=False
    )

    values = {}

    path = CALIB / "calib_cam_to_cam.txt"

    for line in path.read_text().splitlines():

        if ":" in line:
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip()

    K = np.array(
        values["P_rect_02"].split(),
        dtype=np.float64
    ).reshape(3, 4)[:, :3]

    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.isfinite(K).all()
    ):
        raise ValueError("Invalid calibration.")

    return transform, K


# ======================================================
# LIDAR PROJECTION AND Z BUFFER
# ======================================================

def project_cloud(xyz, transform, K, w, h):

    xyz = np.asarray(xyz)

    cam = (
        xyz @ transform[:3, :3].T
        + transform[:3, 3]
    )

    valid = (
        np.isfinite(cam).all(axis=1)
        & (cam[:, 2] > 0.1)
    )

    cam = cam[valid]
    xyz = xyz[valid]

    uvw = cam @ K.T

    uv = uvw[:, :2] / uvw[:, 2:3]

    inside = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
    )

    pixels = np.rint(
        uv[inside]
    ).astype(np.int32)

    xyz = xyz[inside]
    depth = cam[inside, 2]

    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < w)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < h)
    )

    pixels = pixels[inside]
    xyz = xyz[inside]
    depth = depth[inside]

    if len(pixels) == 0:
        return pixels, xyz, depth

    pixel_ids = (
        pixels[:, 1].astype(np.int64) * w
        + pixels[:, 0]
    )

    order = np.lexsort(
        (depth, pixel_ids)
    )

    ids = pixel_ids[order]

    keep = order[
        np.r_[True, ids[1:] != ids[:-1]]
    ]

    return (
        pixels[keep],
        xyz[keep],
        depth[keep]
    )


# ======================================================
# OBJECT POINT ASSOCIATION
# ======================================================

def associate(box, pixels, depth):

    x1, y1, x2, y2 = map(float, box)

    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)

    u = pixels[:, 0]
    v = pixels[:, 1]

    def select(a, b, c, d):

        return np.flatnonzero(
            (u >= a)
            & (u <= c)
            & (v >= b)
            & (v <= d)
        )

    idx = select(
        x1 + 0.10 * bw,
        y1 + 0.08 * bh,
        x2 - 0.10 * bw,
        y2 - 0.12 * bh
    )

    fallback = len(idx) < 4

    if fallback:

        idx = select(
            x1, y1, x2, y2
        )

    if len(idx) < 4:
        return idx, True

    ordered = idx[
        np.argsort(depth[idx])
    ]

    z = depth[ordered]

    gaps = np.clip(
        0.45 + 0.025 * z[:-1],
        0.45,
        1.25
    )

    groups = np.split(
        ordered,
        np.flatnonzero(
            np.diff(z) > gaps
        ) + 1
    )

    scored = []

    for group in groups:

        if len(group) < 4:
            continue

        dx = (
            u[group] - (x1 + x2) / 2
        ) / (bw / 2)

        dy = (
            v[group] - (y1 + y2) / 2
        ) / (bh / 2)

        centrality = np.mean(
            np.exp(-(dx * dx + dy * dy))
        )

        score = (
            np.sqrt(len(group))
            * centrality
            / (
                1 + np.median(depth[group]) / 50
            )
        )

        scored.append(
            (float(score), group)
        )

    if not scored:
        return idx, True

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    best, chosen = scored[0]

    competing = (
        len(scored) > 1
        and scored[1][0] >= 0.85 * best
    )

    spread = (
        np.percentile(depth[chosen], 90)
        - np.percentile(depth[chosen], 10)
    )

    uncertain = (
        fallback
        or len(chosen) < 6
        or competing
        or spread > 4.0
    )

    return chosen, bool(uncertain)


# ======================================================
# OBJECT DISTANCE ESTIMATION
# ======================================================

def estimate_range(
    indices,
    xyz,
    shared,
    confidence,
    uncertain
):

    indices = np.asarray(
        indices,
        dtype=np.int64
    )

    unique = indices[
        np.asarray(shared)[indices] == 1
    ]

    if len(unique) < 6:
        return None, "unavailable", unique

    ranges = np.linalg.norm(
        xyz[unique],
        axis=1
    )

    median = np.median(ranges)

    mad = np.median(
        np.abs(ranges - median)
    )

    keep = (
        np.abs(ranges - median)
        <= max(0.25, 3 * 1.4826 * mad)
    )

    retained = unique[keep]
    ranges = ranges[keep]

    if len(retained) < 6:
        return None, "unavailable", retained

    value = float(
        np.median(ranges)
    )

    iqr = (
        np.percentile(ranges, 75)
        - np.percentile(ranges, 25)
    )

    supported = (
        not uncertain
        and confidence >= 0.50
        and len(retained) >= 10
        and iqr <= max(1.0, 0.15 * value)
    )

    status = (
        "supported"
        if supported
        else "provisional"
    )

    return value, status, retained


# ======================================================
# OBJECT LABELS
# ======================================================

def draw_label(
    image,
    label,
    x,
    y,
    color,
    occupied
):

    import cv2

    h, w = image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), base = cv2.getTextSize(
        label, font, 0.42, 1
    )

    bw = tw + 10
    bh = th + base + 8

    x = int(
        np.clip(
            x, 0, max(0, w - bw)
        )
    )

    positions = [
        y - bh,
        y,
        y + bh,
        y - 2 * bh,
        y + 2 * bh,
        y - 3 * bh,
        y + 3 * bh
    ]

    candidates = [
        int(np.clip(p, 0, max(0, h - bh)))
        for p in positions
    ]

    top = candidates[0]

    for candidate in candidates:

        rect = (
            x,
            candidate,
            x + bw,
            candidate + bh
        )

        overlap = any(
            rect[0] < r[2]
            and rect[2] > r[0]
            and rect[1] < r[3]
            and rect[3] > r[1]
            for r in occupied
        )

        if not overlap:
            top = candidate
            break

    occupied.append(
        (x, top, x + bw, top + bh)
    )

    cv2.rectangle(
        image,
        (x, top),
        (x + bw, top + bh),
        (12, 16, 24),
        -1
    )

    cv2.putText(
        image,
        label,
        (x + 5, top + th + 3),
        font,
        0.42,
        color,
        1,
        cv2.LINE_AA
    )


# ======================================================
# CSV EXPORT
# ======================================================

def write_csv(path, rows, columns):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)


# ======================================================
# SEQUENTIAL CAMERA-LIDAR PROCESSING
# ======================================================

def process_video():

    import cv2

    from ultralytics import YOLO

    validate_sequence()

    transform, K = load_calibration()

    weights = sorted(
        ROOT.rglob("yolov8n.pt")
    )

    model = YOLO(
        str(weights[0])
        if weights
        else "yolov8n.pt"
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    frames_dir = OUTPUT / "frames"

    frames_dir.mkdir(exist_ok=True)

    video_path = (
        OUTPUT / "sequential_perception.mp4"
    )

    writer = None
    video_size = None

    frame_rows = []
    object_rows = []

    total_start = time.perf_counter()

    try:

        for n, frame_id in enumerate(
            frame_ids, 1
        ):

            started = time.perf_counter()

            image = cv2.imread(
                str(camera_files[frame_id])
            )

            if image is None:
                raise RuntimeError(
                    f"Cannot read frame {frame_id}"
                )

            h, w = image.shape[:2]

            pixels, xyz, depth = project_cloud(
                load_cloud(frame_id),
                transform,
                K,
                w,
                h
            )

            result = model.predict(
                source=image,
                conf=0.25,
                imgsz=640,
                device="cpu",
                verbose=False
            )[0]

            detections = []

            usage = np.zeros(
                len(pixels),
                dtype=np.int32
            )

            for b in result.boxes:

                name = result.names[
                    int(b.cls.item())
                ]

                if name not in CLASSES:
                    continue

                x1, y1, x2, y2 = (
                    b.xyxy[0].cpu().numpy()
                )

                box = (
                    int(np.clip(x1, 0, w - 1)),
                    int(np.clip(y1, 0, h - 1)),
                    int(np.clip(x2, 0, w - 1)),
                    int(np.clip(y2, 0, h - 1))
                )

                if (
                    box[2] <= box[0]
                    or box[3] <= box[1]
                ):
                    continue

                confidence = float(
                    b.conf.item()
                )

                idx, uncertain = associate(
                    box,
                    pixels,
                    depth
                )

                np.add.at(
                    usage,
                    idx,
                    1
                )

                detections.append(
                    (
                        name,
                        confidence,
                        box,
                        idx,
                        uncertain
                    )
                )

            canvas = image.copy()

            counts = {
                "supported": 0,
                "provisional": 0,
                "unavailable": 0
            }

            occupied = []

            for object_id, item in enumerate(
                detections, 1
            ):

                name, conf, box, idx, uncertain = item

                if (
                    len(idx)
                    and np.mean(usage[idx] > 1) > 0.35
                ):
                    uncertain = True

                range_m, status, retained = (
                    estimate_range(
                        idx,
                        xyz,
                        usage,
                        conf,
                        uncertain
                    )
                )

                counts[status] += 1

                color = COLORS[status]

                x1, y1, x2, y2 = box

                for u, v in pixels[retained]:

                    cv2.circle(
                        canvas,
                        (int(u), int(v)),
                        1,
                        color,
                        -1
                    )

                cv2.rectangle(
                    canvas,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = f"{name} {conf:.0%} | "

                if range_m is None:

                    label += "N/A"

                else:

                    label += f"{range_m:.1f}m"

                    if status == "provisional":
                        label += "?"

                draw_label(
                    canvas,
                    label,
                    x1,
                    y1,
                    color,
                    occupied
                )

                object_rows.append({
                    "frame_id": frame_id,
                    "object_id": object_id,
                    "class": name,
                    "confidence": round(conf, 5),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "range_m": (
                        ""
                        if range_m is None
                        else round(range_m, 4)
                    ),
                    "status": status,
                    "lidar_points": len(retained)
                })

            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            header = 43
            footer = 57

            dashboard = cv2.copyMakeBorder(
                canvas,
                header,
                footer,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(14, 19, 28)
            )

            cv2.putText(
                dashboard,
                "ROADVISION AI | SEQUENTIAL CAMERA-LIDAR PERCEPTION",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (245, 245, 245),
                1,
                cv2.LINE_AA
            )

            line = (
                f"Frame {n}/{len(frame_ids)}"
                f" | ID: {frame_id}"
                f" | Objects: {len(detections)}"
                f" | Supported: {counts['supported']}"
                f" | Provisional: {counts['provisional']}"
                f" | Unavailable: {counts['unavailable']}"
            )

            cv2.putText(
                dashboard,
                line,
                (14, h + header + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (120, 240, 180),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                dashboard,
                f"LiDAR pixels: {len(pixels)}"
                f" | Compute: {elapsed_ms:.1f} ms"
                " | Recorded-data research prototype",
                (14, h + header + 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (200, 205, 210),
                1,
                cv2.LINE_AA
            )

            dh, dw = dashboard.shape[:2]

            if dh % 2 or dw % 2:

                dashboard = cv2.copyMakeBorder(
                    dashboard,
                    0,
                    dh % 2,
                    0,
                    dw % 2,
                    cv2.BORDER_CONSTANT,
                    value=(14, 19, 28)
                )

            size = (
                dashboard.shape[1],
                dashboard.shape[0]
            )

            if writer is None:

                video_size = size

                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    FPS,
                    size
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        "Cannot open MP4 writer."
                    )

            if size != video_size:
                raise RuntimeError(
                    "Frame dimensions changed."
                )

            writer.write(dashboard)

            saved = cv2.imwrite(
                str(frames_dir / f"{frame_id}.jpg"),
                dashboard
            )

            if not saved:
                raise RuntimeError(
                    f"Cannot save frame {frame_id}"
                )

            frame_rows.append({
                "frame_id": frame_id,
                "objects": len(detections),
                **counts,
                "projected_points": len(pixels),
                "processing_ms": round(elapsed_ms, 3)
            })

            print(
                f"[{n:03}/{len(frame_ids)}]"
                f" Frame {frame_id}"
                f" | Objects {len(detections)}"
                f" | Supported {counts['supported']}"
                f" | {elapsed_ms:.1f} ms"
            )

    finally:

        if writer is not None:
            writer.release()

    cap = cv2.VideoCapture(
        str(video_path)
    )

    decoded = 0

    try:

        while cap.read()[0]:
            decoded += 1

    finally:

        cap.release()

    verified = (
        decoded == len(frame_ids)
        == len(frame_rows)
    )

    average_ms = float(
        np.mean([
            r["processing_ms"]
            for r in frame_rows
        ])
    )

    summary = {
        "project": "RoadVision AI",
        "step": 47,
        "matched_frames": len(frame_ids),
        "processed_frames": len(frame_rows),
        "decoded_frames": decoded,
        "video_verified": verified,
        "total_detection_instances": len(object_rows),
        "average_processing_ms": round(average_ms, 2),
        "compute_fps": (
            round(1000 / average_ms, 2)
            if average_ms > 0
            else None
        ),
        "video_fps": FPS,
        "video_duration_seconds": decoded / FPS,
        "total_seconds": round(
            time.perf_counter() - total_start,
            2
        ),
        "object_ids": "Per-frame IDs, not persistent tracks",
        "purpose": "Recorded-data research prototype, not validated for driving decisions"
    }

    write_csv(
        OUTPUT / "frame_metrics.csv",
        frame_rows,
        [
            "frame_id",
            "objects",
            "supported",
            "provisional",
            "unavailable",
            "projected_points",
            "processing_ms"
        ]
    )

    write_csv(
        OUTPUT / "object_detections.csv",
        object_rows,
        [
            "frame_id",
            "object_id",
            "class",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "range_m",
            "status",
            "lidar_points"
        ]
    )

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n========== STEP 47 SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"Outputs saved: {OUTPUT}")

    if not verified:
        raise RuntimeError(
            "Video frame count validation failed."
        )

    print("Step 47 execution finished.")


# ======================================================
# MODERN OPEN3D 360-DEGREE LIDAR VIEWER
# ======================================================

def play_lidar():

    import ctypes
    import open3d as o3d

    from open3d.visualization import (
        gui,
        rendering
    )

    validate_sequence()

    app = gui.Application.instance

    app.initialize()

    title = (
        "RoadVision AI | 360 LiDAR Animation"
    )

    window = app.create_window(
        title,
        1400,
        850
    )

    widget = gui.SceneWidget()

    widget.scene = rendering.Open3DScene(
        window.renderer
    )

    widget.scene.set_background(
        [0.015, 0.025, 0.045, 1.0]
    )

    widget.scene.show_skybox(False)

    material = rendering.MaterialRecord()

    material.shader = "defaultUnlit"

    material.point_size = 2.5

    status = gui.Label(
        "Initializing LiDAR viewer..."
    )

    window.add_child(widget)

    window.add_child(status)

    total = len(frame_ids)

    state = {
        "index": 0,
        "playing": False,
        "ready": False,
        "next_time": 0.0
    }

    visited = set()

    center = np.zeros(3)

    camera_distance = 100.0

    user32 = None

    if sys.platform == "win32":

        user32 = ctypes.windll.user32

        user32.FindWindowW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p
        ]

        user32.FindWindowW.restype = (
            ctypes.c_void_p
        )

        user32.IsIconic.argtypes = [
            ctypes.c_void_p
        ]

        user32.IsIconic.restype = (
            ctypes.c_int
        )

    # Validate window before rendering.

    def window_ready():

        rect = window.content_rect

        if (
            rect.width <= 0
            or rect.height <= 0
            or not window.is_visible
        ):
            return False

        if user32 is not None:

            hwnd = user32.FindWindowW(
                None,
                title
            )

            if hwnd and user32.IsIconic(hwnd):
                return False

        return (
            widget.frame.width > 0
            and widget.frame.height > 0
        )

    # Responsive viewer layout.

    def on_layout(context):

        rect = window.content_rect

        header = int(
            context.theme.font_size * 2
        )

        if (
            rect.width > 0
            and rect.height > header
        ):

            status.frame = gui.Rect(
                rect.x,
                rect.y,
                rect.width,
                header
            )

            widget.frame = gui.Rect(
                rect.x,
                rect.y + header,
                rect.width,
                rect.height - header
            )

    window.set_on_layout(on_layout)

    # Frame and playback information.

    def update_status():

        mode = (
            "Playing"
            if state["playing"]
            else "Paused"
        )

        status.text = (
            f"Frame {state['index'] + 1}/{total}"
            f" | {mode}"
            " | SPACE: Play/Pause"
            " | N/B: Next/Previous"
            " | R: Restart"
            " | Q: Close"
        )

    # Render current LiDAR scan.

    def show_frame(index):

        nonlocal center, camera_distance

        index = max(
            0,
            min(index, total - 1)
        )

        xyz = np.asarray(
            load_cloud(frame_ids[index]),
            dtype=np.float64
        )

        if len(xyz) == 0:
            raise RuntimeError(
                f"Empty LiDAR frame: {frame_ids[index]}"
            )

        height = np.clip(
            (xyz[:, 2] + 2.0) / 5.0,
            0.0,
            1.0
        )

        colors = np.column_stack([
            0.10 + 0.90 * height,
            0.65 + 0.20 * height,
            0.95 - 0.85 * height
        ])

        cloud = o3d.geometry.PointCloud()

        cloud.points = (
            o3d.utility.Vector3dVector(xyz)
        )

        cloud.colors = (
            o3d.utility.Vector3dVector(colors)
        )

        if widget.scene.has_geometry("lidar"):

            widget.scene.remove_geometry(
                "lidar"
            )

        widget.scene.add_geometry(
            "lidar",
            cloud,
            material,
            False
        )

        if not state["ready"]:

            bounds = (
                cloud.get_axis_aligned_bounding_box()
            )

            center = bounds.get_center()

            camera_distance = max(
                float(
                    np.max(bounds.get_extent())
                ),
                20.0
            )

            widget.setup_camera(
                60.0,
                bounds,
                center
            )

            state["ready"] = True

        state["index"] = index

        visited.add(index)

        update_status()

        widget.force_redraw()

        window.post_redraw()

    # Perspective view.

    def perspective():

        eye = center + np.array([
            -0.7,
            -0.5,
            0.7
        ]) * camera_distance

        widget.look_at(
            center,
            eye,
            [0, 0, 1]
        )

    # Top view.

    def top_view():

        eye = center + np.array([
            0,
            0,
            camera_distance
        ])

        widget.look_at(
            center,
            eye,
            [1, 0, 0]
        )

    # Zoom.

    def zoom(factor):

        pose = np.linalg.inv(
            np.asarray(
                widget.scene.camera.get_view_matrix()
            )
        )

        eye = pose[:3, 3]

        forward = -pose[:3, 2]

        up = pose[:3, 1]

        distance = max(
            np.linalg.norm(center - eye),
            1.0
        )

        target = (
            eye + forward * distance
        )

        new_eye = (
            target
            - forward * distance * factor
        )

        widget.look_at(
            target,
            new_eye,
            up
        )

    # Point size.

    def resize_points(delta):

        material.point_size = float(
            np.clip(
                material.point_size + delta,
                1.0,
                10.0
            )
        )

        if widget.scene.has_geometry("lidar"):

            widget.scene.modify_geometry_material(
                "lidar",
                material
            )

    # Animation event loop.

    def on_tick():

        if not window_ready():

            state["next_time"] = 0.0

            return False

        if not state["ready"]:

            show_frame(0)

            perspective()

            return True

        if not state["playing"]:

            return False

        now = time.monotonic()

        if now < state["next_time"]:

            return False

        if state["index"] >= total - 1:

            state["playing"] = False

            update_status()

            print(
                f"Playback finished: "
                f"{len(visited)}/{total} unique frames"
            )

            return True

        show_frame(
            state["index"] + 1
        )

        state["next_time"] = (
            now + 1.0 / FPS
        )

        return True

    # Keyboard controls.

    def on_key(event):

        if event.type != gui.KeyEvent.Type.DOWN:
            return False

        key = event.key

        if key == gui.KeyName.Q:

            app.quit()

            return True

        if (
            not state["ready"]
            or not window_ready()
        ):
            return False

        if key == gui.KeyName.SPACE:

            if not event.is_repeat:

                if state["index"] == total - 1:
                    show_frame(0)

                state["playing"] = not state["playing"]

                state["next_time"] = 0.0

        elif key == gui.KeyName.N:

            state["playing"] = False

            show_frame(
                state["index"] + 1
            )

        elif key == gui.KeyName.B:

            state["playing"] = False

            show_frame(
                state["index"] - 1
            )

        elif key == gui.KeyName.R:

            state["playing"] = False

            show_frame(0)

        elif key == gui.KeyName.ONE:

            perspective()

        elif key == gui.KeyName.TWO:

            top_view()

        elif key == gui.KeyName.Z:

            zoom(0.85)

        elif key == gui.KeyName.X:

            zoom(1.15)

        elif key == gui.KeyName.P:

            resize_points(1)

        elif key == gui.KeyName.M:

            resize_points(-1)

        else:

            return False

        update_status()

        widget.force_redraw()

        window.post_redraw()

        return True

    window.set_on_key(on_key)

    window.set_on_tick_event(on_tick)

    print("\n========== MODERN LIDAR VIEWER ==========")

    print(f"Open3D version: {o3d.__version__}")

    print(f"Total frames: {total}")

    print("\n3D VIEWER CONTROLS")

    print("SPACE : Play/Pause")

    print("N : Next frame")

    print("B : Previous frame")

    print("R : Restart")

    print("1 : Perspective view")

    print("2 : Top view")

    print("Z/X : Zoom in/out")

    print("P/M : Point size")

    print("Mouse drag : Rotate")

    print("Mouse scroll : Zoom")

    print("Q : Close viewer")

    app.run()

    print(
        f"Unique frames displayed: "
        f"{len(visited)}/{total}"
    )

    print("LiDAR animation finished.")


# ======================================================
# MAIN EXECUTION
# ======================================================

if __name__ == "__main__":

    if "--lidar" in sys.argv:

        play_lidar()

    else:

        process_video()