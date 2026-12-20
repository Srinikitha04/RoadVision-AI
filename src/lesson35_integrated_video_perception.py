"""RoadVision AI - Step 51: integrated recorded-data perception video."""

import hashlib
import json
import math
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids,
    validate_sequence, write_csv
)

from lesson33_unique_tracking_ids import read_csv


BASE = ROOT / "outputs"

SEQ = BASE / "sequential_perception"
TRACK = BASE / "bytetrack_tracking"
IDENTITY = BASE / "unique_tracking_ids"
MOTION = BASE / "movement_trajectory_analysis"

OUTPUT = BASE / "integrated_video_perception"

W, H = 1920, 1080

BG = (18, 15, 12)
PANEL = (36, 27, 21)
WHITE = (241, 239, 234)
MUTED = (177, 166, 151)
CYAN = (235, 185, 73)
GREEN = (120, 235, 100)
AMBER = (56, 177, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# Validation helpers

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def report(path, step, count_key):

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    require(
        data.get("step") == step
        and data.get("video_verified") is True,
        f"Step {step} report not verified"
    )

    require(
        data.get(count_key) == len(frame_ids),
        f"Step {step} frame count mismatch"
    )

    return data


def group_rows(rows):

    groups = defaultdict(list)

    valid = set(frame_ids)

    for row in rows:

        require(
            row["frame_id"] in valid,
            "Unknown frame in CSV"
        )

        groups[row["frame_id"]].append(row)

    return groups


def signature(rows, fields):

    return Counter(
        tuple(r[k] for k in fields)
        for r in rows
    )


# Validate all previous modules

def validate_inputs():

    validate_sequence()

    s47 = report(
        SEQ / "summary.json",
        47,
        "decoded_frames"
    )

    s48 = report(
        TRACK / "summary.json",
        48,
        "decoded_frames"
    )

    s49 = report(
        IDENTITY / "identity_summary.json",
        49,
        "decoded_video_frames"
    )

    s50 = report(
        MOTION / "trajectory_summary.json",
        50,
        "decoded_video_frames"
    )

    require(
        s49["registry_unique"] is True
        and s49["sequence"] == DRIVE.name,
        "Identity registry mismatch"
    )

    require(
        s50["ego_motion_compensated"] is False,
        "Unexpected trajectory coordinate scope"
    )

    require(

        s49["tracking_result_sha256"]
        == hashlib.sha256(
            (TRACK / "tracked_objects.csv").read_bytes()
        ).hexdigest(),

        "Step 48 data changed; "
        "regenerate Steps 49 and 50"
    )

    seq_frames = read_csv(
        SEQ / "frame_metrics.csv"
    )

    track_frames = read_csv(
        TRACK / "tracking_frames.csv"
    )

    for table in (seq_frames, track_frames):

        require(
            [r["frame_id"] for r in table] == frame_ids,
            "Frame CSV order mismatch"
        )

    for folder in (
        SEQ / "frames",
        TRACK / "frames"
    ):

        require(

            {
                p.stem for p in folder.glob("*.jpg")
            } == set(frame_ids),

            f"Saved frame set mismatch: {folder}"
        )

    seq_rows = read_csv(
        SEQ / "object_detections.csv"
    )

    track_rows = read_csv(
        TRACK / "tracked_objects.csv"
    )

    id_rows = read_csv(
        IDENTITY / "unique_track_observations.csv"
    )

    motion_rows = read_csv(
        MOTION / "motion_observations.csv"
    )

    registry = read_csv(
        IDENTITY / "track_registry.csv"
    )

    require(
        bool(track_rows)
        and bool(id_rows)
        and bool(motion_rows),
        "Empty tracking CSV"
    )

    tracked_fields = list(track_rows[0])

    identity_fields = list(id_rows[0])

    require(

        signature(track_rows, tracked_fields)
        == signature(id_rows, tracked_fields),

        "Step 48 and 49 observations differ"
    )

    require(

        signature(id_rows, identity_fields)
        == signature(motion_rows, identity_fields),

        "Step 49 and 50 observations differ"
    )

    require(

        len(seq_rows)
        == s47["total_detection_instances"],

        "Step 47 total mismatch"
    )

    ids = {

        r["unique_id"]

        for r in id_rows

        if r["unique_id"]
    }

    require(

        ids == {
            r["unique_id"] for r in registry
        }

        and len(ids)
        == len(registry)
        == s48["distinct_track_ids"]
        == s49["distinct_unique_ids"]
        == s50["tracks"],

        "Track registry count mismatch"
    )

    require(

        sum(
            bool(r["unique_id"])
            for r in id_rows
        )

        == s48["tracked_observations"]
        == s49["observations"],

        "Track observation mismatch"
    )

    require(

        len(motion_rows) == s50["observations"],

        "Motion observation mismatch"
    )

    sg, tg, mg = map(
        group_rows,
        (seq_rows, track_rows, motion_rows)
    )

    metrics = []

    seen = set()

    for a, b in zip(seq_frames, track_frames):

        fid = a["frame_id"]

        active = {

            r["track_id"]

            for r in tg[fid]

            if r["track_id"] != ""
        }

        require(

            len(active) == sum(
                r["track_id"] != ""
                for r in tg[fid]
            ),

            f"Duplicate track ID: {fid}"
        )

        require(

            len(sg[fid]) == int(a["objects"]),

            f"Detection count mismatch: {fid}"
        )

        require(

            len(active) == int(b["active_tracks"]),

            f"Active count mismatch: {fid}"
        )

        require(

            len(tg[fid]) - len(active)
            == int(b["untracked_returned"]),

            f"Untracked count mismatch: {fid}"
        )

        require(

            len(active - seen)
            == int(b["new_tracks"]),

            f"New ID count mismatch: {fid}"
        )

        seen.update(active)

        ranges = Counter(
            r["range_status"] for r in tg[fid]
        )

        detection_ranges = Counter(
            r["status"] for r in sg[fid]
        )

        for key in (
            "supported",
            "provisional",
            "unavailable"
        ):

            require(

                ranges[key] == int(b[key])

                and detection_ranges[key] == int(a[key]),

                f"Range count mismatch: {fid}"
            )

        motion = Counter(
            r["motion_pair_status"]
            for r in mg[fid]
        )

        metrics.append({

            "frame_id": fid,

            "detections": int(a["objects"]),

            "active_tracks": len(active),

            "new_tracks": int(b["new_tracks"]),

            "cumulative_track_ids": len(seen),

            "supported_ranges":
                ranges["supported"],

            "provisional_ranges":
                ranges["provisional"],

            "unavailable_ranges":
                ranges["unavailable"],

            "supported_motion_pairs":
                motion["supported_pair"],

            "provisional_motion_pairs":
                motion["provisional_pair"],

            "projected_lidar_points":
                int(b["projected_points"]),

            "tracking_compute_ms":
                float(b["processing_ms"])
        })

    counts = Counter(
        r["motion_pair_status"]
        for r in motion_rows
    )

    require(

        dict(counts)
        == s50["motion_pair_status_counts"],

        "Motion status count mismatch"
    )

    return metrics, mg, s49, s50


# Drawing utilities

def put(
    img,
    message,
    xy,
    scale=0.65,
    color=WHITE,
    thickness=1
):

    cv2.putText(

        img,

        str(message),

        xy,

        FONT,

        scale,

        color,

        thickness,

        cv2.LINE_AA
    )


def fit(img, width, height):

    h, w = img.shape[:2]

    scale = min(
        width / w,
        height / h
    )

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(

        img,

        (nw, nh),

        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    box = np.full(
        (height, width, 3),
        BG,
        np.uint8
    )

    x = (width - nw) // 2
    y = (height - nh) // 2

    box[y:y + nh, x:x + nw] = resized

    return box


def panel(
    canvas,
    image,
    x, y, w, h,
    title
):

    cv2.rectangle(

        canvas,

        (x, y),

        (x + w - 1, y + h - 1),

        PANEL,

        -1
    )

    put(

        canvas,

        title,

        (x + 14, y + 26),

        0.65,

        CYAN,

        1
    )

    canvas[
        y + 36:y + h - 8,
        x + 8:x + w - 8
    ] = fit(

        image,

        w - 16,

        h - 44
    )


def finite(value):

    try:

        n = float(value)

        return n if math.isfinite(n) else None

    except (ValueError, TypeError):

        return None


# Bird's-eye view generation

def bev(rows, width=900, height=328):

    img = np.full(
        (height, width, 3),
        PANEL,
        np.uint8
    )

    scale = min(
        (width - 100) / 50,
        (height - 54) / 50
    )

    ox = width // 2

    oy = round(
        height - 32 - 5 * scale
    )

    def pixel(right, forward):

        return (

            round(ox + right * scale),

            round(oy - forward * scale)
        )

    for forward in range(0, 46, 10):

        a = pixel(-25, forward)
        b = pixel(25, forward)

        cv2.line(
            img,
            a, b,
            (72, 62, 54),
            1
        )

        put(
            img,
            f"{forward}m",
            (a[0] - 48, a[1] + 4),
            0.4,
            MUTED
        )

    for right in range(-20, 21, 10):

        a = pixel(right, -5)
        b = pixel(right, 45)

        cv2.line(
            img,
            a, b,
            (72, 62, 54),
            1
        )

        put(

            img,

            str(right),

            (a[0] - 8, height - 10),

            0.4,

            MUTED
        )

    cv2.drawMarker(

        img,

        pixel(0, 0),

        WHITE,

        cv2.MARKER_CROSS,

        14,

        2
    )

    outside = 0
    missing = 0

    points = []

    for r in rows:

        x = finite(r["center_x_m"])
        y = finite(r["center_y_m"])

        if x is None or y is None:

            missing += 1

            continue

        right = -y

        if not (
            -25 <= right <= 25
            and -5 <= x <= 45
        ):

            outside += 1

            continue

        p = pixel(right, x)

        supported = (
            r["range_status"] == "supported"
        )

        color = GREEN if supported else AMBER

        cv2.circle(
            img,
            p,
            5,
            color,
            -1
        )

        points.append((

            math.hypot(x, y),

            p,

            r["short_id"],

            color
        ))

    occupied = []

    for _, (x, y), label, color in sorted(

        points,

        key=lambda p: p[0]
    ):

        if not label:

            continue

        draw_x = min(x + 7, width - 75)

        draw_y = max(30, y - 5)

        rect = (
            draw_x,
            draw_y - 12,
            draw_x + 68,
            draw_y + 3
        )

        if any(

            rect[0] < r[2]
            and rect[2] > r[0]
            and rect[1] < r[3]
            and rect[3] > r[1]

            for r in occupied
        ):

            continue

        occupied.append(rect)

        put(
            img,
            label,
            (draw_x, draw_y),
            0.39,
            color
        )

    put(

        img,

        "Green: supported range | Orange: provisional",

        (12, 17),

        0.48
    )

    put(

        img,

        f"Outside plot: {outside} | "
        f"Missing position: {missing}",

        (width - 350, height - 10),

        0.42,

        MUTED
    )

    return img


# Integrated perception dashboard

def compose(
    fusion,
    tracking,
    trajectory,
    rows,
    m,
    index,
    total
):

    canvas = np.full(

        (H, W, 3),

        BG,

        np.uint8
    )

    put(

        canvas,

        "ROADVISION AI | INTEGRATED VIDEO PERCEPTION",

        (24, 44),

        1.05,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame {index:03}/{total} | {m['frame_id']}",

        (1430, 44),

        0.65,

        CYAN
    )

    items = [

        ("DETECTIONS", m["detections"]),

        ("ACTIVE TRACK IDs", m["active_tracks"]),

        ("SUPPORTED RANGES", m["supported_ranges"]),

        ("PROVISIONAL RANGES", m["provisional_ranges"]),

        (
            "MOTION PAIRS",
            m["supported_motion_pairs"]
            + m["provisional_motion_pairs"]
        ),

        ("LiDAR PIXELS", m["projected_lidar_points"])
    ]

    for i, (label, value) in enumerate(items):

        x = 24 + i * 316

        cv2.rectangle(

            canvas,

            (x, 66),

            (x + 295, 141),

            PANEL,

            -1
        )

        put(

            canvas,

            label,

            (x + 12, 86),

            0.49,

            MUTED
        )

        put(

            canvas,

            value,

            (x + 12, 126),

            0.95,

            CYAN,

            2
        )

    panel(

        canvas,

        fusion,

        24, 157, 928, 416,

        "Camera-LiDAR perception | Step 47"
    )

    panel(

        canvas,

        tracking,

        968, 157, 928, 416,

        "ByteTrack camera-LiDAR tracking | Step 48"
    )

    panel(

        canvas,

        trajectory,

        24, 585, 928, 416,

        "Unique IDs and image trajectories | Steps 49-50"
    )

    panel(

        canvas,

        bev(rows),

        968, 585, 928, 416,

        "Sensor-relative associated positions | Current frame"
    )

    put(

        canvas,

        "Recorded-data research prototype | "
        "No ego-motion compensation | "
        "Not validated for driving decisions",

        (24, 1043),

        0.66,

        MUTED
    )

    return canvas


# Full integrated video generation

def render(metrics, groups):

    source_video = (
        MOTION / "trajectory_video.mp4"
    )

    cap = cv2.VideoCapture(
        str(source_video)
    )

    writer = None

    video = (
        OUTPUT / "integrated_perception_video.mp4"
    )

    try:

        require(

            cap.isOpened(),

            f"Cannot open {source_video}"
        )

        require(

            abs(
                cap.get(cv2.CAP_PROP_FPS) - FPS
            ) < 0.1,

            "Trajectory video FPS mismatch"
        )

        writer = cv2.VideoWriter(

            str(video),

            cv2.VideoWriter_fourcc(*"mp4v"),

            FPS,

            (W, H)
        )

        require(

            writer.isOpened(),

            "Cannot create integrated video"
        )

        for n, m in enumerate(metrics, 1):

            fid = m["frame_id"]

            fusion = cv2.imread(

                str(
                    SEQ / "frames" / f"{fid}.jpg"
                )
            )

            tracking = cv2.imread(

                str(
                    TRACK / "frames" / f"{fid}.jpg"
                )
            )

            ok, trajectory = cap.read()

            require(

                fusion is not None

                and tracking is not None

                and ok,

                f"Missing source frame {fid}"
            )

            canvas = compose(

                fusion,

                tracking,

                trajectory,

                groups[fid],

                m,

                n,

                len(metrics)
            )

            writer.write(canvas)

            if n == 1:

                require(

                    cv2.imwrite(

                        str(
                            OUTPUT
                            / "integrated_video_dashboard.png"
                        ),

                        canvas
                    ),

                    "Cannot save dashboard"
                )

            print(

                f"[{n}/{len(metrics)}] "

                f"Integrated frame {fid}"
            )

        require(

            not cap.read()[0],

            "Trajectory video contains extra frames"
        )

    finally:

        cap.release()

        if writer is not None:

            writer.release()

    return video


# Output video verification

def verify_video(path):

    cap = cv2.VideoCapture(str(path))

    count = 0

    try:

        require(

            cap.isOpened(),

            "Cannot reopen integrated video"
        )

        require(

            abs(
                cap.get(cv2.CAP_PROP_FPS) - FPS
            ) < 0.1,

            "Output FPS mismatch"
        )

        while True:

            ok, img = cap.read()

            if not ok:

                break

            require(

                img.shape[:2] == (H, W),

                "Output dimensions mismatch"
            )

            count += 1

    finally:

        cap.release()

    return count


# Main execution

def main():

    start = time.perf_counter()

    metrics, groups, s49, s50 = validate_inputs()

    print(
        "Source reports, frame lists and "
        "observation consistency: PASSED"
    )

    OUTPUT.mkdir(

        parents=True,

        exist_ok=True
    )

    video = render(
        metrics,
        groups
    )

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "Integrated video frame count mismatch"
    )

    write_csv(

        OUTPUT / "integrated_frame_metrics.csv",

        metrics,

        list(metrics[0])
    )

    summary = {

        "project": "RoadVision AI",

        "step": 51,

        "sequence": DRIVE.name,

        "source_data_checks_passed": True,

        "integrated_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "video_resolution": [W, H],

        "video_fps": FPS,

        "video_duration_seconds":
            round(decoded / FPS, 2),

        "distinct_track_ids":
            s49["distinct_unique_ids"],

        "observations":
            s50["observations"],

        "supported_motion_pairs":
            s50["supported_pairs"],

        "provisional_motion_pairs":
            s50["provisional_pairs"],

        "ego_motion_compensated": False,

        "synchronization":
            "Named JPEG frames and CSV order; "
            "trajectory video decoded in sequence order",

        "purpose":
            "Recorded-data research prototype, "
            "not validated for driving decisions",

        "processing_seconds":
            round(
                time.perf_counter() - start,
                2
            )
    }

    (OUTPUT / "integrated_video_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(
        "\n========== STEP 51 INTEGRATED VIDEO SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUTPUT}")

    print("STEP 51 EXECUTION FINISHED")


if __name__ == "__main__":

    main()