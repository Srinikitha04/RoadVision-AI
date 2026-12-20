"""RoadVision AI - Step 65: offline time-to-zero-range proxy."""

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

from lesson48_relative_closing_rate import (
    process, DEADBAND, WINDOW
)


BASE = ROOT / "outputs"

CLOSING = BASE / "relative_closing_rate"

PROX = BASE / "object_proximity_analysis"

OUT = BASE / "ttc_proxy_analysis"


SHORT_S = 2.0

MEDIUM_S = 5.0

GRAY = (155, 155, 155)

PURPLE = (220, 135, 215)


CATEGORIES = (
    "short_interval",
    "medium_interval",
    "long_interval",
    "unavailable",
    "excluded_class"
)


def classify_proxy(row):

    category = row["closing_category"]

    distance = number(row["range_m"])

    raw = number(row["closing_rate_mps"])

    smooth = number(
        row["median_supported_closing_rate_mps"]
    )

    proxy = ""

    raw_proxy = ""

    band = "unavailable"

    if row["road_user_candidate"] != "True":

        band = "excluded_class"

        reason = "excluded_class"

    elif category.endswith("_rate_review"):

        reason = "large_rate_review"

    elif category.startswith("provisional_"):

        reason = "provisional_motion"

    elif category == "no_usable_pair":

        reason = "no_usable_pair"

    elif category != "supported_closing":

        reason = "not_currently_closing"

    elif (
        row["range_usable"] != "True"
        or row["range_status"] != "supported"
        or row["motion_pair_status"] != "supported_pair"
        or row["class_status"] != "consistent"
        or not row["unique_id"]
        or distance is None
        or distance <= 0
        or raw is None
        or raw <= DEADBAND
    ):

        reason = "invalid_proxy_prerequisites"

    elif (
        int(row["supported_window_count"]) != WINDOW
        or smooth is None
    ):

        reason = "insufficient_supported_window"

    elif smooth <= DEADBAND:

        reason = "median_not_closing"

    else:

        value = distance / smooth

        proxy = round(value, 4)

        raw_proxy = round(distance / raw, 4)

        band = (
            "short_interval" if value <= SHORT_S
            else "medium_interval" if value <= MEDIUM_S
            else "long_interval"
        )

        reason = "supported_range_extrapolation"

    return {
        **row,
        "proxy_available": proxy != "",
        "time_to_zero_range_proxy_s": proxy,
        "raw_range_proxy_s": raw_proxy,
        "proxy_category": band,
        "proxy_reason": reason
    }


def frame_metrics(fid, rows):

    counts = Counter(
        r["proxy_category"]
        for r in rows
    )

    times = [
        r["time_to_zero_range_proxy_s"]
        for r in rows
        if r["proxy_available"]
    ]

    return {
        "frame_id": fid,

        "observations": len(rows),

        **{
            k: counts[k]
            for k in CATEGORIES
        },

        "available_proxies": len(times),

        "minimum_proxy_s": (
            min(times)
            if times
            else ""
        )
    }


def color_for(r):

    c = r["proxy_category"]

    if c == "short_interval":

        return ORANGE

    if c == "medium_interval":

        return CYAN

    if c == "long_interval":

        return WHITE

    if r["proxy_reason"] == "provisional_motion":

        return PURPLE

    return GRAY


def dashboard(image, rows, m, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | TIME-TO-ZERO-RANGE PROXY",
        (24, 43),
        .96,
        WHITE,
        2
    )

    put(
        canvas,
        f"Frame {n}/{len(frame_ids)}",
        (1370, 43),
        .67,
        CYAN
    )

    cards = [
        (
            "Available proxies",
            m["available_proxies"]
        ),
        (
            "Short interval",
            m["short_interval"]
        ),
        (
            "Medium interval",
            m["medium_interval"]
        ),
        (
            "Long interval",
            m["long_interval"]
        ),
        (
            "Unavailable",
            m["unavailable"]
        )
    ]

    for j, (label, value) in enumerate(cards):

        x = 20 + j * 316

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
            .58,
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

        x1, y1, x2, y2 = (
            int(round(float(r[k])))
            for k in ("x1", "y1", "x2", "y2")
        )

        color = color_for(r)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        value = r["time_to_zero_range_proxy_s"]

        label = (
            "proxy N/A"
            if value == ""
            else f"proxy {value:.2f}s"
        )

        draw_label(
            image,
            f"{r['short_id']} {r['class']} {label}",
            x1,
            y1,
            color,
            occupied
        )

    put(
        canvas,
        "Recorded camera | hypothetical range extrapolation",
        (24, 215),
        .68,
        CYAN
    )

    canvas[235:675, 20:980] = fit(
        image,
        960,
        440
    )

    shortest = m["minimum_proxy_s"]

    label = (
        "N/A" if shortest == ""
        else f"{shortest:.2f} s"
    )

    put(
        canvas,
        f"Minimum available time proxy: {label}",
        (24, 720),
        .73,
        WHITE,
        2
    )

    put(
        canvas,
        "Current range / median of three supported closing rates",
        (24, 760),
        .62,
        WHITE
    )

    put(
        canvas,
        "Available proxy observations",
        (1010, 215),
        .68,
        CYAN
    )

    put(
        canvas,
        "ID / class",
        (1015, 253),
        .57,
        GRAY
    )

    put(
        canvas,
        "Range m",
        (1250, 253),
        .56,
        GRAY
    )

    put(
        canvas,
        "Proxy s",
        (1430, 253),
        .56,
        GRAY
    )

    cv2.line(
        canvas,
        (1015, 270),
        (1570, 270),
        (75, 75, 75),
        1
    )

    valid = sorted(
        [
            r for r in rows
            if r["proxy_available"]
        ],
        key=lambda r: r["time_to_zero_range_proxy_s"]
    )

    if not valid:

        put(
            canvas,
            "No eligible estimate in this frame.",
            (1015, 315),
            .62,
            GRAY
        )

    for j, r in enumerate(valid[:8]):

        y = 307 + j * 52

        color = color_for(r)

        put(
            canvas,
            f"{r['short_id']} {r['class']}",
            (1015, y),
            .55,
            color
        )

        put(
            canvas,
            f"{float(r['range_m']):.2f}",
            (1250, y),
            .60,
            WHITE
        )

        put(
            canvas,
            f"{r['time_to_zero_range_proxy_s']:.2f}",
            (1430, y),
            .68,
            color,
            2
        )

    put(
        canvas,
        f"Additional available proxies: {max(0, len(valid) - 8)}",
        (1015, 750),
        .51,
        GRAY
    )

    put(
        canvas,
        "Orange: short | Cyan: medium | White: long | Gray/Purple: no eligible proxy",
        (24, 815),
        .56,
        WHITE
    )

    put(
        canvas,
        "OFFLINE RESEARCH ONLY | No path-intersection test or actual TTC prediction. Not driving guidance.",
        (24, 866),
        .57,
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

    (OUT / "ttc_proxy_summary.json").unlink(
        missing_ok=True
    )

    s64 = read_json(
        CLOSING / "closing_rate_summary.json"
    )

    s63 = read_json(
        PROX / "proximity_summary.json"
    )

    require(
        s64["step"] == 64
        and s63["step"] == 63
        and s64["sequence"]
        == s63["sequence"]
        == DRIVE.name
        and s64["video_verified"]
        and s63["video_verified"]
        and s64["processed_frames"]
        == s64["decoded_video_frames"]
        == s63["processed_frames"]
        == len(frame_ids),
        "Complete Step 63 and Step 64 first"
    )

    source = read_csv(
        CLOSING / "closing_rate_observations.csv"
    )

    prox = read_csv(
        PROX / "proximity_observations.csv"
    )

    require(
        source and prox
        and len(source) == len(prox)
        == s64["observations"]
        == s63["observations"],
        "Proximity or closing-rate count mismatch"
    )

    require(
        s64["thresholds"]["small_change_mps"] == DEADBAND
        and s64["thresholds"]["median_window_pairs"] == WINDOW,
        "Step 64 configuration mismatch"
    )

    fields = tuple(prox[0])

    def sign(r):

        return tuple(
            r[k] for k in fields
        )

    require(
        Counter(map(sign, source))
        == Counter(map(sign, prox)),
        "Step 64 source records differ from Step 63"
    )

    keys = set()

    for r in source:

        require(
            r["frame_id"] in set(frame_ids),
            "Unknown source frame"
        )

        if r["unique_id"]:

            key = (
                r["frame_id"],
                r["unique_id"]
            )

            require(
                key not in keys,
                "Duplicate tracking identity in frame"
            )

            keys.add(key)

    recomputed = process(
        source,
        frame_ids
    )

    check_fields = fields + (
        "motion_pair_status",
        "closing_rate_mps",
        "closing_category",
        "closing_reason",
        "supported_window_count",
        "median_supported_closing_rate_mps"
    )

    require(
        Counter(
            tuple(
                str(r[k])
                for k in check_fields
            )
            for r in recomputed
        )
        == Counter(
            tuple(
                r[k]
                for k in check_fields
            )
            for r in source
        ),
        "Step 64 closing-rate output differs from recomputed data"
    )

    rows = [
        classify_proxy(r)
        for r in source
    ]

    valid = [
        r for r in rows
        if r["proxy_available"]
    ]

    groups = defaultdict(list)

    tracks = defaultdict(list)

    for r in rows:

        groups[r["frame_id"]].append(r)

        if r["unique_id"]:

            tracks[r["unique_id"]].append(r)

    metrics = [
        frame_metrics(f, groups[f])
        for f in frame_ids
    ]

    require(
        sum(
            sum(m[k] for k in CATEGORIES)
            for m in metrics
        ) == len(rows)
        and sum(
            m["available_proxies"]
            for m in metrics
        ) == len(valid),
        "Proxy classification totals mismatch"
    )

    best = min(
        metrics,
        key=lambda m: (
            m["minimum_proxy_s"] == "",
            m["minimum_proxy_s"]
            if m["minimum_proxy_s"] != ""
            else float("inf")
        )
    )

    video = OUT / "ttc_proxy_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create proxy video"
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

            canvas = dashboard(
                image,
                groups[fid],
                m,
                n
            )

            writer.write(canvas)

            if fid == best["frame_id"]:

                save_png(
                    OUT / "ttc_proxy_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] {fid} | "
                f"Available proxies: {m['available_proxies']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Proxy video frame mismatch"
    )

    track_rows = []

    for uid, records in tracks.items():

        counts = Counter(
            r["proxy_category"]
            for r in records
        )

        values = [
            r["time_to_zero_range_proxy_s"]
            for r in records
            if r["proxy_available"]
        ]

        track_rows.append({
            "unique_id": uid,

            "short_id": records[0]["short_id"],

            "dominant_class": records[0]["dominant_class"],

            "observations": len(records),

            **{
                k: counts[k]
                for k in CATEGORIES
            },

            "available_proxies": len(values),

            "minimum_proxy_s": (
                min(values)
                if values
                else ""
            )
        })

    track_rows.sort(
        key=lambda r: r["short_id"]
    )

    write_csv(
        OUT / "ttc_proxy_observations.csv",
        rows,
        list(rows[0])
    )

    write_csv(
        OUT / "ttc_proxy_available.csv",
        valid,
        list(rows[0])
    )

    write_csv(
        OUT / "ttc_proxy_frame_metrics.csv",
        metrics,
        list(metrics[0])
    )

    write_csv(
        OUT / "ttc_proxy_track_metrics.csv",
        track_rows,
        [
            "unique_id",
            "short_id",
            "dominant_class",
            "observations",
            *CATEGORIES,
            "available_proxies",
            "minimum_proxy_s"
        ]
    )

    counts = Counter(
        r["proxy_category"]
        for r in rows
    )

    summary = {
        "project": "RoadVision AI",

        "step": 65,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "observations": len(rows),

        "distinct_track_ids": len(tracks),

        "available_proxies": len(valid),

        "proxy_category_counts": {
            k: counts[k]
            for k in CATEGORIES
        },

        "proxy_reason_counts": dict(
            Counter(
                r["proxy_reason"]
                for r in rows
            )
        ),

        "frames_with_available_proxy": sum(
            m["available_proxies"] > 0
            for m in metrics
        ),

        "minimum_available_proxy_s": (
            min(
                r["time_to_zero_range_proxy_s"]
                for r in valid
            )
            if valid
            else None
        ),

        "experimental_time_bands_s": {
            "short_upper": SHORT_S,
            "medium_upper": MEDIUM_S
        },

        "median_window_pairs": WINDOW,

        "dashboard_frame": best["frame_id"],

        "ego_motion_compensated": False,

        "path_intersection_checked": False,

        "upstream_manual_review_pending":
            s63["upstream_manual_review_pending"],

        "scope": (
            "Hypothetical time to zero median LiDAR return range "
            "if supported median radial closing rate stays constant; "
            "not actual TTC, clearance, collision probability "
            "or driving advice"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "ttc_proxy_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 65 TTC PROXY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 65 EXECUTION FINISHED")


if __name__ == "__main__":

    main()