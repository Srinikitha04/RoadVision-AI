import json
import time

from collections import Counter, defaultdict

import cv2
import numpy as np

from ultralytics import YOLO

from lesson31_sequential_frame_processing import (
    ROOT,
    FPS,
    CLASSES,
    COLORS,
    camera_files,
    frame_ids,
    validate_sequence,
    load_cloud,
    load_calibration,
    project_cloud,
    associate,
    estimate_range,
    draw_label,
    write_csv
)


OUTPUT = ROOT / "outputs" / "bytetrack_tracking"


# ====================================================
# ROADVISION AI - STEP 48
# BYTETRACK OBJECT TRACKING
# ====================================================

def main():

    validate_sequence()

    transform, K = load_calibration()

    weights = sorted(ROOT.rglob("yolov8n.pt"))

    model = YOLO(
        str(weights[0])
        if weights
        else "yolov8n.pt"
    )

    names = model.names

    items = (
        names.items()
        if isinstance(names, dict)
        else enumerate(names)
    )

    class_ids = [
        int(i)
        for i, name in items
        if name in CLASSES
    ]

    if not class_ids:
        raise RuntimeError(
            "Model has no requested road classes."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    frames_dir = OUTPUT / "frames"

    frames_dir.mkdir(exist_ok=True)

    video_path = OUTPUT / "tracking_video.mp4"

    writer = None
    video_size = None

    frame_rows = []
    object_rows = []

    seen = set()

    observations = Counter()

    track_classes = defaultdict(set)

    total_start = time.perf_counter()

    try:

        for number, frame_id in enumerate(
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

            # ByteTrack tracking across frames.

            result = model.track(
                source=image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.10,
                imgsz=640,
                device="cpu",
                classes=class_ids,
                verbose=False
            )[0]

            detections = []

            usage = np.zeros(
                len(pixels),
                dtype=np.int32
            )

            if result.boxes is not None:

                boxes = result.boxes

                ids = (
                    boxes.id.int().cpu().tolist()
                    if boxes.id is not None
                    else [None] * len(boxes)
                )

                coords = boxes.xyxy.cpu().numpy()

                classes = boxes.cls.int().cpu().tolist()

                confidence = boxes.conf.cpu().tolist()

                for coord, class_id, conf, track_id in zip(
                    coords,
                    classes,
                    confidence,
                    ids
                ):

                    name = result.names[class_id]

                    x1, y1, x2, y2 = coord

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
                            float(conf),
                            track_id,
                            box,
                            idx,
                            uncertain
                        )
                    )

            canvas = image.copy()

            occupied = []

            current_ids = set()

            new_tracks = 0

            counts = Counter()

            untracked = 0

            for item in detections:

                name, conf, track_id, box, idx, uncertain = item

                if (
                    len(idx)
                    and np.mean(usage[idx] > 1) > 0.35
                ):
                    uncertain = True

                range_m, status, retained = estimate_range(
                    idx,
                    xyz,
                    usage,
                    conf,
                    uncertain
                )

                counts[status] += 1

                if track_id is None:

                    untracked += 1

                else:

                    track_id = int(track_id)

                    if track_id in current_ids:
                        raise RuntimeError(
                            f"Duplicate track ID {track_id}"
                            f" in {frame_id}"
                        )

                    current_ids.add(track_id)

                    if track_id not in seen:

                        new_tracks += 1

                        seen.add(track_id)

                    observations[track_id] += 1

                    track_classes[track_id].add(name)

                x1, y1, x2, y2 = box

                # Sensor-relative 3D position.

                center = (
                    np.median(
                        xyz[retained],
                        axis=0
                    )
                    if range_m is not None
                    and len(retained)
                    else None
                )

                object_rows.append({
                    "frame_id": frame_id,

                    "track_id": (
                        ""
                        if track_id is None
                        else track_id
                    ),

                    "class": name,

                    "confidence": round(conf, 5),

                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,

                    "center_u": round((x1 + x2) / 2, 2),

                    "center_v": round((y1 + y2) / 2, 2),

                    "range_m": (
                        ""
                        if range_m is None
                        else round(range_m, 4)
                    ),

                    "range_status": status,

                    "lidar_points": len(retained),

                    "center_x_m": (
                        ""
                        if center is None
                        else round(float(center[0]), 4)
                    ),

                    "center_y_m": (
                        ""
                        if center is None
                        else round(float(center[1]), 4)
                    ),

                    "center_z_m": (
                        ""
                        if center is None
                        else round(float(center[2]), 4)
                    )
                })

                color = COLORS[status]

                # Draw associated LiDAR points.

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

                identity = (
                    "ID pending"
                    if track_id is None
                    else f"ID {track_id:03d}"
                )

                distance = (
                    "N/A"
                    if range_m is None
                    else (
                        f"{range_m:.1f}m"
                        + (
                            "?"
                            if status == "provisional"
                            else ""
                        )
                    )
                )

                draw_label(
                    canvas,
                    f"{identity} | {name} | {distance}",
                    x1,
                    y1,
                    color,
                    occupied
                )

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            # Tracking dashboard.

            dashboard = cv2.copyMakeBorder(
                canvas,
                44,
                60,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(14, 19, 28)
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            cv2.putText(
                dashboard,
                "ROADVISION AI | BYTETRACK CAMERA-LIDAR TRACKING",
                (14, 29),
                font,
                0.65,
                (245, 245, 245),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                dashboard,
                f"Frame {number}/{len(frame_ids)}"
                f" | ID: {frame_id}"
                f" | Active IDs: {len(current_ids)}"
                f" | New IDs: {new_tracks}"
                f" | Total IDs: {len(seen)}",
                (14, h + 65),
                font,
                0.50,
                (120, 240, 180),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                dashboard,
                f"Supported: {counts['supported']}"
                f" | Provisional: {counts['provisional']}"
                f" | Unavailable: {counts['unavailable']}"
                f" | {elapsed:.1f} ms"
                " | Recorded data",
                (14, h + 87),
                font,
                0.46,
                (210, 210, 210),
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
                        "Cannot create tracking video."
                    )

            if size != video_size:
                raise RuntimeError(
                    "Unexpected change in frame size."
                )

            writer.write(dashboard)

            saved = cv2.imwrite(
                str(
                    frames_dir / f"{frame_id}.jpg"
                ),
                dashboard
            )

            if not saved:
                raise RuntimeError(
                    f"Cannot save frame {frame_id}"
                )

            frame_rows.append({
                "frame_id": frame_id,

                "active_tracks": len(current_ids),

                "new_tracks": new_tracks,

                "untracked_returned": untracked,

                "supported": counts["supported"],

                "provisional": counts["provisional"],

                "unavailable": counts["unavailable"],

                "projected_points": len(pixels),

                "processing_ms": round(elapsed, 3)
            })

            print(
                f"[{number}/{len(frame_ids)}]"
                f" Frame {frame_id}"
                f" | Active IDs: {len(current_ids)}"
                f" | New: {new_tracks}"
                f" | {elapsed:.1f} ms"
            )

    finally:

        if writer is not None:
            writer.release()

    # =================================================
    # VIDEO VERIFICATION
    # =================================================

    decoded = 0

    capture = cv2.VideoCapture(
        str(video_path)
    )

    try:

        while capture.read()[0]:
            decoded += 1

    finally:

        capture.release()

    verified = (
        decoded
        == len(frame_ids)
        == len(frame_rows)
    )

    # =================================================
    # EXPORT TRACKING RESULTS
    # =================================================

    write_csv(
        OUTPUT / "tracking_frames.csv",
        frame_rows,
        [
            "frame_id",
            "active_tracks",
            "new_tracks",
            "untracked_returned",
            "supported",
            "provisional",
            "unavailable",
            "projected_points",
            "processing_ms"
        ]
    )

    write_csv(
        OUTPUT / "tracked_objects.csv",
        object_rows,
        [
            "frame_id",
            "track_id",
            "class",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_u",
            "center_v",
            "range_m",
            "range_status",
            "lidar_points",
            "center_x_m",
            "center_y_m",
            "center_z_m"
        ]
    )

    average_ms = float(
        np.mean([
            row["processing_ms"]
            for row in frame_rows
        ])
    )

    # =================================================
    # TRACKING SUMMARY
    # =================================================

    summary = {

        "project": "RoadVision AI",

        "step": 48,

        "tracker": "ByteTrack",

        "matched_frames": len(frame_ids),

        "processed_frames": len(frame_rows),

        "decoded_frames": decoded,

        "video_verified": verified,

        "distinct_track_ids": len(seen),

        "tracked_observations": sum(
            observations.values()
        ),

        "ids_observed_multiple_frames": sum(
            n > 1
            for n in observations.values()
        ),

        "ids_with_multiple_class_names": sum(
            len(c) > 1
            for c in track_classes.values()
        ),

        "untracked_returned_observations": sum(
            r["untracked_returned"]
            for r in frame_rows
        ),

        "average_processing_ms": round(
            average_ms, 2
        ),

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

        "track_scope": (
            "One sequence, one tracker run; "
            "not ground-truth identities"
        ),

        "coordinates": (
            "Median selected LiDAR returns, "
            "sensor-relative meters"
        ),

        "purpose": (
            "Research prototype, "
            "not validated for driving decisions"
        )
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 48 TRACKING SUMMARY =========="
    )

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nOutputs saved: {OUTPUT}")

    if not verified:
        raise RuntimeError(
            "Tracking video frame verification failed."
        )

    if not any(
        n > 1
        for n in observations.values()
    ):
        raise RuntimeError(
            "No recurring track ID; "
            "persistent tracking not demonstrated."
        )

    print("\nSTEP 48 EXECUTION FINISHED")


if __name__ == "__main__":

    main()