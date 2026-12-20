"""RoadVision AI - Step 64: offline relative closing-rate analysis."""

import json
import time
from collections import Counter, defaultdict, deque
from statistics import median

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv, draw_label
)

from lesson34_movement_trajectory_analysis import (
    get_times, analyze
)

from lesson36_birds_eye_view_transformation import (
    W, H, BG, PANEL, WHITE, CYAN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require, number
)

from lesson47_object_proximity_analysis import classify


BASE = ROOT / "outputs"

IDS = BASE / "unique_tracking_ids"

PROX = BASE / "object_proximity_analysis"

MOTION = BASE / "movement_trajectory_analysis"

OUT = BASE / "relative_closing_rate"


DEADBAND = 0.5

RATE_REVIEW = 15.0

WINDOW = 3


GRAY = (155, 155, 155)

PURPLE = (220, 135, 215)

YELLOW = (55, 220, 255)


CATEGORIES = (
    "supported_closing",
    "supported_opening",
    "supported_small_change",
    "provisional_closing",
    "provisional_opening",
    "provisional_small_change",
    "supported_rate_review",
    "provisional_rate_review",
    "no_usable_pair",
    "excluded_class"
)


MOTION_FIELDS = (
    "time_s",
    "interval_s",
    "range_change_m",
    "range_rate_mps",
    "sensor_xy_shift_m",
    "motion_pair_status"
)


def categorize(row, previous):

    status = row["motion_pair_status"]

    rate = number(row["range_rate_mps"])

    interval = number(row["interval_s"])

    if row["road_user_candidate"] != "True":

        return "", "excluded_class", "Not a road-user class"

    if status not in (
        "supported_pair",
        "provisional_pair"
    ):

        return "", "no_usable_pair", status

    if (
        not row["unique_id"]
        or previous is None
        or int(row["frame_id"]) != int(previous["frame_id"]) + 1
        or row["class"] != previous["class"]
        or row["range_usable"] != "True"
        or previous["range_usable"] != "True"
        or interval is None
        or interval <= 0
        or rate is None
    ):

        return (
            "",
            "no_usable_pair",
            "Pair prerequisites unavailable"
        )

    closing = round(-rate, 4)

    evidence = (
        "supported"
        if status == "supported_pair"
        else "provisional"
    )

    if abs(closing) > RATE_REVIEW:

        return (
            closing,
            f"{evidence}_rate_review",
            "Large range-rate magnitude"
        )

    trend = (
        "closing"
        if closing > DEADBAND
        else "opening"
        if closing < -DEADBAND
        else "small_change"
    )

    return (
        closing,
        f"{evidence}_{trend}",
        "Experimental range trend"
    )


def process(rows, ordered_frames):

    position = {
        fid: i
        for i, fid in enumerate(ordered_frames)
    }

    rows = sorted(
        rows,
        key=lambda r: (
            position[r["frame_id"]],
            r["short_id"]
        )
    )

    previous = {}

    windows = defaultdict(
        lambda: deque(maxlen=WINDOW)
    )

    result = []

    for r in rows:

        uid = r["unique_id"]

        last = previous.get(uid) if uid else None

        rate, category, reason = categorize(
            r,
            last
        )

        smooth = ""

        count = 0

        if uid:

            window = windows[uid]

            if category in (
                "supported_closing",
                "supported_opening",
                "supported_small_change"
            ):

                if (
                    last is None
                    or position[r["frame_id"]]
                    != position[last["frame_id"]] + 1
                ):

                    window.clear()

                window.append(float(rate))

                count = len(window)

                if count == WINDOW:

                    smooth = round(
                        float(median(window)),
                        4
                    )

            else:

                window.clear()

            previous[uid] = r

        result.append({
            **r,
            "closing_rate_mps": rate,
            "closing_category": category,
            "closing_reason": reason,
            "supported_window_count": count,
            "median_supported_closing_rate_mps": smooth
        })

    return result


def count_frame(fid, rows):

    counts = Counter(
        r["closing_category"] for r in rows
    )

    return {
        "frame_id": fid,

        "observations": len(rows),

        **{
            k: counts[k]
            for k in CATEGORIES
        },

        "median_window_ready": sum(
            r["median_supported_closing_rate_mps"] != ""
            for r in rows
        )
    }


def color_for(r):

    c = r["closing_category"]

    if c.endswith("_rate_review"):

        return YELLOW

    if c.startswith("provisional_"):

        return PURPLE

    if c == "supported_closing":

        return ORANGE

    if c == "supported_opening":

        return CYAN

    return GRAY


def dashboard(image, rows, m, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | RELATIVE CLOSING RATE",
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
            "Supported closing",
            m["supported_closing"]
        ),
        (
            "Supported opening",
            m["supported_opening"]
        ),
        (
            "Provisional trends",
            sum(
                m[k]
                for k in CATEGORIES
                if k.startswith("provisional_")
                and not k.endswith("_review")
            )
        ),
        (
            "Large-rate reviews",
            m["supported_rate_review"]
            + m["provisional_rate_review"]
        ),
        (
            "No usable pair",
            m["no_usable_pair"]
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

        rate = r["closing_rate_mps"]

        value = (
            "N/A" if rate == ""
            else f"{rate:+.1f}m/s"
        )

        if r["closing_category"].startswith("provisional_"):

            value += "?"

        if r["closing_category"].endswith("_rate_review"):

            value += "*"

        draw_label(
            image,
            f"{r['short_id']} {r['class']} {value}",
            x1,
            y1,
            color,
            occupied
        )

    put(
        canvas,
        "Camera observations | signed range closing rate",
        (24, 215),
        .68,
        CYAN
    )

    canvas[235:675, 20:980] = fit(
        image,
        960,
        440
    )

    put(
        canvas,
        "Positive: decreasing range | Negative: increasing range",
        (24, 720),
        .68,
        WHITE
    )

    put(
        canvas,
        f"Three-pair supported median available: {m['median_window_ready']}",
        (24, 760),
        .65,
        WHITE
    )

    put(
        canvas,
        "Current road-user motion observations",
        (1010, 215),
        .68,
        CYAN
    )

    put(
        canvas,
        "ID / class",
        (1015, 255),
        .56,
        GRAY
    )

    put(
        canvas,
        "Raw m/s",
        (1265, 255),
        .56,
        GRAY
    )

    put(
        canvas,
        "Median m/s",
        (1410, 255),
        .56,
        GRAY
    )

    cv2.line(
        canvas,
        (1015, 270),
        (1570, 270),
        (70, 70, 70),
        1
    )

    eligible = [
        r for r in rows
        if r["road_user_candidate"] == "True"
    ]

    eligible.sort(
        key=lambda r: (
            r["closing_rate_mps"] == "",
            -abs(r["closing_rate_mps"])
            if r["closing_rate_mps"] != ""
            else 0,
            r["short_id"]
        )
    )

    for j, r in enumerate(eligible[:8]):

        y = 307 + j * 52

        color = color_for(r)

        rate = r["closing_rate_mps"]

        smooth = r["median_supported_closing_rate_mps"]

        put(
            canvas,
            f"{r['short_id']} {r['class']}",
            (1015, y),
            .55,
            color
        )

        put(
            canvas,
            "N/A" if rate == ""
            else f"{rate:+.2f}",
            (1265, y),
            .62,
            color
        )

        put(
            canvas,
            "N/A" if smooth == ""
            else f"{smooth:+.2f}",
            (1410, y),
            .62,
            WHITE
        )

    put(
        canvas,
        f"Additional road-user observations: {max(0, len(eligible) - 8)}",
        (1015, 750),
        .50,
        GRAY
    )

    put(
        canvas,
        "Orange: closing | Cyan: opening | Purple: provisional | Yellow: large-rate review | Gray: other / unknown",
        (24, 815),
        .52,
        WHITE
    )

    put(
        canvas,
        "OFFLINE RESEARCH | No ego-motion compensation. Range trends are not vehicle speeds or collision warnings.",
        (24, 866),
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

    (OUT / "closing_rate_summary.json").unlink(
        missing_ok=True
    )

    s63 = read_json(
        PROX / "proximity_summary.json"
    )

    s50 = read_json(
        MOTION / "trajectory_summary.json"
    )

    s61 = read_json(
        BASE
        / "temporal_annotation_quality"
        / "temporal_annotation_summary.json"
    )

    require(
        s63["step"] == 63
        and s63["sequence"] == DRIVE.name
        and s63["video_verified"]
        and s63["processed_frames"]
        == s63["decoded_video_frames"]
        == len(frame_ids),
        "Complete Step 63 first"
    )

    require(
        s50["step"] == 50
        and s50["video_verified"]
        and s50["decoded_video_frames"] == len(frame_ids)
        and s61["step"] == 61
        and s61["sequence"] == DRIVE.name
        and s61["video_verified"]
        and s61["decoded_video_frames"] == len(frame_ids)
        and s61["temporal_integrity_passed"],
        "Step 50 or Step 61 prerequisites incomplete"
    )

    base = read_csv(
        IDS / "unique_track_observations.csv"
    )

    prox = read_csv(
        PROX / "proximity_observations.csv"
    )

    motion = read_csv(
        MOTION / "motion_observations.csv"
    )

    require(
        base and prox and motion
        and len(base) == len(prox) == len(motion)
        == s63["observations"]
        == s50["observations"]
        == s61["observations"],
        "Observation count mismatch"
    )

    columns = tuple(base[0])

    def signature(r):

        return tuple(
            r[k] for k in columns
        )

    require(
        Counter(map(signature, base))
        == Counter(map(signature, prox))
        == Counter(map(signature, motion)),
        "Source record mismatch"
    )

    times, timing = get_times(
        frame_ids,
        DRIVE / "velodyne_points" / "timestamps.txt"
    )

    expected, _ = analyze(
        base,
        times
    )

    keys = columns + MOTION_FIELDS

    require(
        Counter(
            tuple(str(r[k]) for k in keys)
            for r in expected
        )
        == Counter(
            tuple(r[k] for k in keys)
            for r in motion
        ),
        "Motion export differs from recomputed data"
    )

    lookup = defaultdict(deque)

    for r in motion:

        lookup[signature(r)].append(r)

    merged = []

    for r in prox:

        check = classify(r)

        require(
            all(
                r[k] == str(check[k])
                for k in (
                    "road_user_candidate",
                    "range_usable",
                    "distance_band",
                    "proximity_category",
                    "range_data_issue"
                )
            ),
            "Proximity export differs from recomputed data"
        )

        a = lookup[signature(r)].popleft()

        merged.append({
            **r,
            **{
                k: a[k]
                for k in MOTION_FIELDS
            }
        })

    rows = process(
        merged,
        frame_ids
    )

    groups = defaultdict(list)

    tracks = defaultdict(list)

    for r in rows:

        groups[r["frame_id"]].append(r)

        if r["unique_id"]:

            tracks[r["unique_id"]].append(r)

    metrics = [
        count_frame(f, groups[f])
        for f in frame_ids
    ]

    require(
        sum(
            sum(m[k] for k in CATEGORIES)
            for m in metrics
        ) == len(rows),
        "Closing category count mismatch"
    )

    best = max(
        metrics,
        key=lambda m: (
            m["supported_closing"],
            m["median_window_ready"]
        )
    )

    video = OUT / "closing_rate_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create closing-rate video"
        )

        for n, m in enumerate(metrics, 1):

            fid = m["frame_id"]

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(
                image is not None,
                f"Cannot read frame {fid}"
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
                    OUT / "closing_rate_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] {fid} | "
                f"Supported closing: {m['supported_closing']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Closing rate video frame mismatch"
    )

    track_rows = []

    for uid, records in tracks.items():

        counts = Counter(
            r["closing_category"]
            for r in records
        )

        track_rows.append({
            "unique_id": uid,

            "short_id": records[0]["short_id"],

            "dominant_class": records[0]["dominant_class"],

            "observations": len(records),

            **{
                k: counts[k]
                for k in CATEGORIES
            },

            "median_window_ready": sum(
                r["median_supported_closing_rate_mps"] != ""
                for r in records
            )
        })

    track_rows.sort(
        key=lambda r: r["short_id"]
    )

    write_csv(
        OUT / "closing_rate_observations.csv",
        rows,
        list(rows[0])
    )

    write_csv(
        OUT / "closing_rate_frame_metrics.csv",
        metrics,
        list(metrics[0])
    )

    write_csv(
        OUT / "closing_rate_track_metrics.csv",
        track_rows,
        [
            "unique_id",
            "short_id",
            "dominant_class",
            "observations",
            *CATEGORIES,
            "median_window_ready"
        ]
    )

    counts = Counter(
        r["closing_category"]
        for r in rows
    )

    summary = {
        "project": "RoadVision AI",

        "step": 64,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "observations": len(rows),

        "distinct_track_ids": len(tracks),

        "motion_pair_status_counts": dict(
            Counter(
                r["motion_pair_status"]
                for r in rows
            )
        ),

        "closing_category_counts": {
            k: counts[k]
            for k in CATEGORIES
        },

        "frames_with_supported_closing": sum(
            m["supported_closing"] > 0
            for m in metrics
        ),

        "median_window_ready_observations": sum(
            m["median_window_ready"]
            for m in metrics
        ),

        "thresholds": {
            "small_change_mps": DEADBAND,
            "large_rate_review_mps": RATE_REVIEW,
            "median_window_pairs": WINDOW
        },

        "dashboard_frame": best["frame_id"],

        "timing_source": timing,

        "ego_motion_compensated": False,

        "scope": (
            "Offline median LiDAR range trends; "
            "positive closing rate means decreasing range, "
            "not absolute object speed or collision confirmation"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "closing_rate_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 64 RELATIVE CLOSING RATE SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 64 EXECUTION FINISHED")


if __name__ == "__main__":

    main()