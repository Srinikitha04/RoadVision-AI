"""RoadVision AI - Step 63: offline object proximity analysis."""

import hashlib
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv, draw_label
)

from lesson36_birds_eye_view_transformation import (
    W, H, BG, PANEL, WHITE, CYAN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require, number
)


BASE = ROOT / "outputs"

IDS = BASE / "unique_tracking_ids"

OUT = BASE / "object_proximity_analysis"


ROAD_USERS = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck"
}


NEAR_M = 8.0

MID_M = 15.0

GRAY = (155, 155, 155)

PURPLE = (220, 135, 215)


CATEGORIES = (
    "supported_near",
    "supported_medium",
    "supported_far",
    "provisional_near",
    "provisional_medium",
    "provisional_far",
    "range_unknown",
    "excluded_class"
)


def classify(row):

    distance = number(row["range_m"])

    evidence = row["range_status"]

    eligible = row["class"] in ROAD_USERS

    issue = ""

    if evidence not in (
        "supported",
        "provisional",
        "unavailable"
    ):

        issue = "unknown_range_status"

    elif evidence in (
        "supported",
        "provisional"
    ) and (
        distance is None or distance <= 0
    ):

        issue = "invalid_available_range"

    elif (
        evidence == "unavailable"
        and distance is not None
    ):

        issue = "unexpected_unavailable_range"

    valid_range = (
        not issue
        and evidence in ("supported", "provisional")
        and distance is not None
        and distance > 0
    )

    if not eligible:

        band = "excluded"

        category = "excluded_class"

    elif not valid_range:

        band = "unknown"

        category = "range_unknown"

    else:

        band = (
            "near" if distance <= NEAR_M
            else "medium" if distance <= MID_M
            else "far"
        )

        category = f"{evidence}_{band}"

    return {
        **row,
        "road_user_candidate": eligible,
        "range_usable": valid_range,
        "distance_band": band,
        "proximity_category": category,
        "range_data_issue": issue
    }


def summarize_frame(fid, rows):

    counts = Counter(
        r["proximity_category"]
        for r in rows
    )

    distances = [
        float(r["range_m"])
        for r in rows
        if r["road_user_candidate"]
        and r["range_usable"]
        and r["range_status"] == "supported"
    ]

    return {
        "frame_id": fid,

        "observations": len(rows),

        "road_user_observations": (
            len(rows) - counts["excluded_class"]
        ),

        **{
            key: counts[key]
            for key in CATEGORIES
        },

        "min_supported_road_user_range_m": (
            min(distances)
            if distances
            else ""
        ),

        "range_data_issues": sum(
            bool(r["range_data_issue"])
            for r in rows
        )
    }


def object_color(row):

    c = row["proximity_category"]

    if c == "supported_near":

        return ORANGE

    if c == "supported_medium":

        return CYAN

    if c.startswith("provisional_"):

        return PURPLE

    return GRAY


def dashboard(image, rows, stats, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | OBJECT PROXIMITY ANALYSIS",
        (24, 43),
        .96,
        WHITE,
        2
    )

    put(
        canvas,
        f"Frame {n}/{len(frame_ids)}",
        (1370, 43),
        .68,
        CYAN
    )

    labels = [
        (
            "Road user observations",
            stats["road_user_observations"]
        ),
        (
            "Supported near",
            stats["supported_near"]
        ),
        (
            "Supported medium",
            stats["supported_medium"]
        ),
        (
            "Provisional ranges",
            sum(
                stats[k]
                for k in CATEGORIES
                if k.startswith("provisional")
            )
        ),
        (
            "Unknown range",
            stats["range_unknown"]
        )
    ]

    for i, (label, value) in enumerate(labels):

        x = 20 + i * 316

        cv2.rectangle(
            canvas,
            (x, 70),
            (x + 300, 170),
            PANEL,
            -1
        )

        put(
            canvas,
            label,
            (x + 12, 97),
            .56,
            CYAN
        )

        put(
            canvas,
            value,
            (x + 12, 145),
            1.05,
            WHITE,
            2
        )

    image = image.copy()

    occupied = []

    for r in rows:

        coords = tuple(
            int(round(float(r[k])))
            for k in ("x1", "y1", "x2", "y2")
        )

        x1, y1, x2, y2 = coords

        color = object_color(r)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        distance = (
            f"{float(r['range_m']):.1f}m"
            if r["range_usable"]
            else "N/A"
        )

        if r["range_status"] == "provisional":

            distance += "?"

        uid = r["short_id"] or "unassigned"

        cls = r["class"] + (
            "*" if r["class_status"] == "mixed"
            else ""
        )

        draw_label(
            image,
            f"{uid} {cls} {distance}",
            x1,
            y1,
            color,
            occupied
        )

    put(
        canvas,
        "Camera observations",
        (25, 215),
        .7,
        CYAN
    )

    canvas[235:675, 20:980] = fit(
        image,
        960,
        440
    )

    value = stats["min_supported_road_user_range_m"]

    text = (
        "N/A" if value == ""
        else f"{value:.2f} m"
    )

    put(
        canvas,
        f"Minimum supported road-user range: {text}",
        (24, 725),
        .70,
        WHITE,
        2
    )

    put(
        canvas,
        "Sensor-relative associated positions",
        (1010, 215),
        .68,
        CYAN
    )

    x0, y0, x1, y1 = 1080, 245, 1540, 740

    def point(right, forward):

        return (
            int(
                round(
                    x0 + (right + 15)
                    / 30 * (x1 - x0)
                )
            ),
            int(
                round(
                    y1 - forward
                    / 40 * (y1 - y0)
                )
            )
        )

    for f in range(0, 41, 10):

        py = point(0, f)[1]

        cv2.line(
            canvas,
            (x0, py),
            (x1, py),
            (67, 67, 67),
            1
        )

        put(
            canvas,
            f"{f}m",
            (1025, py + 5),
            .50,
            GRAY
        )

    for lat in (
        -15, -10, -5, 0, 5, 10, 15
    ):

        px = point(lat, 0)[0]

        cv2.line(
            canvas,
            (px, y0),
            (px, y1),
            (60, 60, 60),
            1
        )

        put(
            canvas,
            str(lat),
            (px - 10, y1 + 24),
            .48,
            GRAY
        )

    cv2.drawMarker(
        canvas,
        point(0, 0),
        WHITE,
        cv2.MARKER_CROSS,
        15,
        2
    )

    outside = 0

    unknown = 0

    for r in rows:

        if not r["road_user_candidate"]:

            continue

        forward = number(
            r.get("center_x_m")
        )

        left = number(
            r.get("center_y_m")
        )

        if (
            not r["range_usable"]
            or forward is None
            or left is None
        ):

            unknown += 1

            continue

        right = -left

        if not (
            0 <= forward <= 40
            and -15 <= right <= 15
        ):

            outside += 1

            continue

        px, py = point(
            right,
            forward
        )

        cv2.circle(
            canvas,
            (px, py),
            5,
            object_color(r),
            -1,
            cv2.LINE_AA
        )

        put(
            canvas,
            r["short_id"],
            (
                min(px + 7, x1 - 65),
                max(py - 7, y0 + 12)
            ),
            .44,
            object_color(r)
        )

    put(
        canvas,
        f"Outside plot: {outside} | Position unavailable: {unknown}",
        (1010, 799),
        .51,
        WHITE
    )

    put(
        canvas,
        "Orange: supported near | Cyan: supported medium | Purple: provisional | Gray: other / unknown",
        (24, 795),
        .53,
        WHITE
    )

    put(
        canvas,
        "* Mixed track class | ? Provisional range | Distance bins are not warning or safety thresholds.",
        (24, 835),
        .57,
        WHITE
    )

    put(
        canvas,
        "OFFLINE RESEARCH ONLY | Median LiDAR return range; not clearance, collision probability or driving advice.",
        (24, 873),
        .56,
        WHITE
    )

    return canvas


def main():

    started = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "proximity_summary.json").unlink(
        missing_ok=True
    )

    qa = read_json(
        BASE
        / "final_annotation_qa"
        / "final_annotation_qa_summary.json"
    )

    s49 = read_json(
        IDS / "identity_summary.json"
    )

    s61 = read_json(
        BASE
        / "temporal_annotation_quality"
        / "temporal_annotation_summary.json"
    )

    require(
        qa["step"] == 62
        and qa["sequence"] == DRIVE.name
        and qa["video_verified"]
        and qa["processed_frames"] == len(frame_ids)
        and qa["integrity_checks_passed"],
        "Complete Step 62 integrity checks first"
    )

    require(
        s49["step"] == 49
        and s61["step"] == 61
        and s49["sequence"]
        == s61["sequence"]
        == DRIVE.name
        and s49["video_verified"]
        and s61["video_verified"]
        and s49["decoded_video_frames"]
        == s61["decoded_video_frames"]
        == len(frame_ids),
        "Identity or temporal QA prerequisite mismatch"
    )

    digest = hashlib.sha256(
        (
            BASE
            / "bytetrack_tracking"
            / "tracked_objects.csv"
        ).read_bytes()
    ).hexdigest()

    require(
        digest == s49["tracking_result_sha256"],
        "Tracking source changed; rerun dependent steps"
    )

    source = read_csv(
        IDS / "unique_track_observations.csv"
    )

    require(
        source
        and len(source) == s61["observations"]
        and sum(
            bool(r["unique_id"])
            for r in source
        ) == s49["observations"],
        "Tracking observation count mismatch"
    )

    valid_ids = set(frame_ids)

    seen = set()

    rows = []

    groups = defaultdict(list)

    for r in source:

        require(
            r["frame_id"] in valid_ids,
            "Unknown tracking frame"
        )

        if r["unique_id"]:

            key = (
                r["frame_id"],
                r["unique_id"]
            )

            require(
                key not in seen,
                "Duplicate tracking identity in frame"
            )

            seen.add(key)

        result = classify(r)

        rows.append(result)

        groups[r["frame_id"]].append(result)

    metrics = [
        summarize_frame(f, groups[f])
        for f in frame_ids
    ]

    require(
        sum(m["observations"] for m in metrics)
        == len(rows),
        "Frame count mismatch"
    )

    require(
        sum(
            sum(m[k] for k in CATEGORIES)
            for m in metrics
        ) == len(rows),
        "Proximity classification count mismatch"
    )

    best = max(
        metrics,
        key=lambda m: (
            m["supported_near"],
            m["provisional_near"],
            m["supported_medium"]
        )
    )

    video = OUT / "proximity_analysis_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create proximity video"
        )

        for n, m in enumerate(metrics, 1):

            fid = m["frame_id"]

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(
                image is not None,
                f"Unreadable frame {fid}"
            )

            result = dashboard(
                image,
                groups[fid],
                m,
                n
            )

            writer.write(result)

            if fid == best["frame_id"]:

                save_png(
                    OUT / "proximity_dashboard.png",
                    result
                )

            print(
                f"[{n}/{len(frame_ids)}] {fid} | "
                f"Supported near: {m['supported_near']} | "
                f"Provisional near: {m['provisional_near']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Proximity video frame mismatch"
    )

    write_csv(
        OUT / "proximity_observations.csv",
        rows,
        list(rows[0])
    )

    write_csv(
        OUT / "proximity_frame_metrics.csv",
        metrics,
        list(metrics[0])
    )

    near = [
        r for r in rows
        if r["distance_band"] == "near"
    ]

    write_csv(
        OUT / "near_range_observations.csv",
        near,
        list(rows[0])
    )

    counts = Counter(
        r["proximity_category"]
        for r in rows
    )

    summary = {
        "project": "RoadVision AI",

        "step": 63,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "observations": len(rows),

        "road_user_observations": (
            len(rows) - counts["excluded_class"]
        ),

        "proximity_category_counts": {
            k: counts[k]
            for k in CATEGORIES
        },

        "frames_with_supported_near": sum(
            m["supported_near"] > 0
            for m in metrics
        ),

        "frames_with_provisional_near": sum(
            m["provisional_near"] > 0
            for m in metrics
        ),

        "range_data_issues": sum(
            m["range_data_issues"]
            for m in metrics
        ),

        "thresholds_m": {
            "near_upper": NEAR_M,
            "medium_upper": MID_M
        },

        "dashboard_frame": best["frame_id"],

        "upstream_manual_review_pending":
            qa["manual_review_pending"],

        "scope": (
            "Experimental bins of median LiDAR return range "
            "on recorded detections; not clearance, "
            "collision risk or driving guidance"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "proximity_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 63 OBJECT PROXIMITY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 63 EXECUTION FINISHED")


if __name__ == "__main__":

    main()