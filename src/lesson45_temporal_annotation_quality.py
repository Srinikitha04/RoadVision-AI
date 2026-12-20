"""RoadVision AI - Step 61: temporal annotation consistency."""

import json
import math
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv
)

from lesson34_movement_trajectory_analysis import (
    get_times, analyze
)

from lesson36_birds_eye_view_transformation import (
    W, H, BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require
)

from lesson44_annotation_geometry_validation import iou


BASE = ROOT / "outputs"

IDS = BASE / "unique_tracking_ids"

MOTION = BASE / "movement_trajectory_analysis"

OUT = BASE / "temporal_annotation_quality"


MIN_IOU = 0.15
CENTER_JUMP = 0.04
AREA_FACTOR = 2.5
RANGE_RATE_REVIEW = 15.0

RED = (65, 75, 245)
GRAY = (155, 155, 155)


ISSUE_COLUMNS = [
    "frame_id",
    "previous_frame_id",
    "unique_id",
    "short_id",
    "source",
    "issue_code",
    "severity",
    "value",
    "detail"
]


def box(row):

    b = np.array([
        float(row[k])
        for k in ("x1", "y1", "x2", "y2")
    ])

    require(
        np.isfinite(b).all()
        and np.all(b[2:] > b[:2]),
        f"Invalid bounding box in {row['frame_id']}"
    )

    return b


def audit(
    rows,
    registry,
    motion,
    expected_motion,
    ids,
    width,
    height
):

    index = {
        fid: i
        for i, fid in enumerate(ids)
    }

    groups = defaultdict(list)
    by_frame = defaultdict(list)

    issues = []
    tracks = []

    metrics = {
        fid: dict(
            frame_id=fid,
            active_ids=0,
            new_ids=0,
            consecutive_pairs=0,
            gap_events=0,
            missing_span_frames=0,
            class_changes=0,
            box_jump_reviews=0,
            area_change_reviews=0,
            supported_pairs=0,
            provisional_pairs=0,
            range_rate_reviews=0,
            unassigned_observations=0,
            review_flags=0,
            integrity_flags=0
        )
        for fid in ids
    }

    def flag(
        row,
        previous,
        code,
        severity,
        value,
        detail
    ):

        fid = row["frame_id"]

        issues.append(dict(
            frame_id=fid,
            previous_frame_id=(
                previous["frame_id"]
                if previous else ""
            ),
            unique_id=row["unique_id"],
            short_id=row["short_id"],
            source="tracking",
            issue_code=code,
            severity=severity,
            value=value,
            detail=detail
        ))

        key = (
            "integrity_flags"
            if severity == "error"
            else "review_flags"
        )

        metrics[fid][key] += 1

    seen = set()

    for r in rows:

        fid = r["frame_id"]
        uid = r["unique_id"]

        require(
            fid in index,
            f"Unknown frame: {fid}"
        )

        by_frame[fid].append(r)

        box(r)

        if not uid:

            metrics[fid]["unassigned_observations"] += 1

            flag(
                r,
                None,
                "unassigned_observation",
                "review",
                "",
                "No assigned ID"
            )

            continue

        key = (uid, fid)

        require(
            key not in seen,
            f"Duplicate ID in frame: {fid}, {uid}"
        )

        seen.add(key)

        groups[uid].append(r)

        metrics[fid]["active_ids"] += 1

    reg = {
        r["unique_id"]: r
        for r in registry
    }

    require(
        len(reg) == len(registry)
        and set(reg) == set(groups),
        "Identity registry differs from observation IDs"
    )

    actual = {
        (r["unique_id"], r["frame_id"]): r
        for r in motion
        if r["unique_id"]
    }

    expected = {
        (r["unique_id"], r["frame_id"]): r
        for r in expected_motion
        if r["unique_id"]
    }

    require(
        len(actual) == sum(
            bool(r["unique_id"]) for r in motion
        )
        and set(actual) == set(expected) == seen,
        "Step 50 motion keys differ from Step 49 observations"
    )

    for uid, records in groups.items():

        records.sort(
            key=lambda r: index[r["frame_id"]]
        )

        start = len(issues)

        gaps = []
        changes = 0
        consecutive = 0
        previous = None

        for r in records:

            fid = r["frame_id"]

            m = metrics[fid]

            gap = (
                0 if previous is None
                else index[fid]
                - index[previous["frame_id"]] - 1
            )

            lifecycle = (
                "new" if previous is None
                else ("returning" if gap else "continuing")
            )

            if (
                r["gap_frames"] != str(gap)
                or r["lifecycle"] != lifecycle
            ):

                flag(
                    r,
                    previous,
                    "lifecycle_metadata_mismatch",
                    "error",
                    gap,
                    f"Expected lifecycle={lifecycle}, gap_frames={gap}"
                )

            a = actual[(uid, fid)]
            e = expected[(uid, fid)]

            keys = (
                "time_s",
                "interval_s",
                "range_change_m",
                "range_rate_mps",
                "sensor_xy_shift_m",
                "motion_pair_status"
            )

            bad = [
                k for k in keys
                if a.get(k) != str(e[k])
            ]

            if bad:

                flag(
                    r,
                    previous,
                    "motion_export_mismatch",
                    "error",
                    "",
                    "Recomputed fields differ: " + "|".join(bad)
                )

            status = e["motion_pair_status"]

            if status == "supported_pair":

                m["supported_pairs"] += 1

                rate = float(e["range_rate_mps"])

                if abs(rate) > RANGE_RATE_REVIEW:

                    m["range_rate_reviews"] += 1

                    flag(
                        r,
                        previous,
                        "large_supported_range_rate",
                        "review",
                        rate,
                        "Sensor-relative range change per second"
                    )

            elif status == "provisional_pair":

                m["provisional_pairs"] += 1

            if previous is None:

                m["new_ids"] += 1

            else:

                changed = (
                    previous["class"] != r["class"]
                )

                if changed:

                    changes += 1

                    m["class_changes"] += 1

                    flag(
                        r,
                        previous,
                        "class_changed",
                        "review",
                        "",
                        previous["class"] + " -> " + r["class"]
                    )

                if gap:

                    gaps.append(gap)

                    m["gap_events"] += 1

                    m["missing_span_frames"] += gap

                    flag(
                        r,
                        previous,
                        "observation_gap",
                        "review",
                        gap,
                        "Unobserved sequence frames within track span"
                    )

                else:

                    consecutive += 1

                    m["consecutive_pairs"] += 1

                    if not changed:

                        b1 = box(previous)
                        b2 = box(r)

                        c1 = (b1[:2] + b1[2:]) / 2
                        c2 = (b2[:2] + b2[2:]) / 2

                        shift = (
                            float(np.linalg.norm(c2 - c1))
                            / math.hypot(width, height)
                        )

                        overlap = iou(b1, b2)

                        area1 = float(
                            np.prod(b1[2:] - b1[:2])
                        )

                        area2 = float(
                            np.prod(b2[2:] - b2[:2])
                        )

                        ratio = (
                            max(area1, area2)
                            / min(area1, area2)
                        )

                        if (
                            overlap < MIN_IOU
                            and shift > CENTER_JUMP
                        ):

                            m["box_jump_reviews"] += 1

                            flag(
                                r,
                                previous,
                                "box_center_jump",
                                "review",
                                round(shift, 4),
                                f"Pair IoU={overlap:.4f}"
                            )

                        if ratio > AREA_FACTOR:

                            m["area_change_reviews"] += 1

                            flag(
                                r,
                                previous,
                                "box_area_change",
                                "review",
                                round(ratio, 4),
                                "Larger/smaller bounding box area"
                            )

            previous = r

        first = records[0]
        last = records[-1]

        span = (
            index[last["frame_id"]]
            - index[first["frame_id"]] + 1
        )

        classes = sorted({
            r["class"] for r in records
        })

        checks = {
            "first_frame": first["frame_id"],
            "last_frame": last["frame_id"],
            "observations": len(records),
            "span_frames": span,
            "missing_frames_in_span": sum(gaps),
            "gap_events": len(gaps),
            "max_gap_frames": max(gaps, default=0),
            "class_changes": changes,
            "observed_classes": "|".join(classes),
            "class_status": (
                "consistent"
                if len(classes) == 1
                else "mixed"
            )
        }

        bad = [
            k for k, v in checks.items()
            if reg[uid].get(k) != str(v)
        ]

        if bad:

            flag(
                last,
                None,
                "registry_metadata_mismatch",
                "error",
                "",
                "Registry fields differ: " + "|".join(bad)
            )

        events = issues[start:]

        tracks.append(dict(
            unique_id=uid,
            short_id=first["short_id"],
            dominant_class=first["dominant_class"],
            observations=len(records),
            first_frame=first["frame_id"],
            last_frame=last["frame_id"],
            span_frames=span,
            consecutive_pairs=consecutive,
            gap_events=len(gaps),
            missing_span_frames=sum(gaps),
            class_changes=changes,
            coverage_fraction=round(
                len(records) / span, 4
            ),
            review_flags=sum(
                i["severity"] == "review"
                for i in events
            ),
            integrity_flags=sum(
                i["severity"] == "error"
                for i in events
            )
        ))

    return issues, tracks, metrics, by_frame


def dashboard(image, rows, events, stats, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | TEMPORAL ANNOTATION QUALITY",
        (24, 42),
        .94,
        WHITE,
        2
    )

    put(
        canvas,
        f"Frame {n}/{len(frame_ids)}",
        (1370, 42),
        .7,
        CYAN
    )

    flagged = {}

    for e in events:

        uid = e["unique_id"]

        if (
            e["severity"] == "error"
            or uid not in flagged
        ):

            flagged[uid] = e["severity"]

    image = image.copy()

    for r in rows:

        x1, y1, x2, y2 = [
            int(round(v)) for v in box(r)
        ]

        uid = r["unique_id"]

        color = (
            RED if flagged.get(uid) == "error"
            else ORANGE if uid in flagged
            else GREEN if uid
            else GRAY
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        put(
            image,
            f"{r['short_id'] or 'Unassigned'} {r['class']}",
            (max(0, x1), max(14, y1 - 5)),
            .42,
            color
        )

    put(
        canvas,
        "Tracking observation review",
        (24, 106),
        .7,
        CYAN
    )

    canvas[130:670, 20:980] = fit(
        image, 960, 540
    )

    put(
        canvas,
        "Current frame temporal audit",
        (1020, 106),
        .7,
        CYAN
    )

    labels = [
        ("Active tracking IDs", "active_ids"),
        ("Consecutive observation pairs", "consecutive_pairs"),
        ("Frame gap events", "gap_events"),
        ("Class change events", "class_changes"),
        ("Bounding box jump reviews", "box_jump_reviews"),
        ("Bounding box area reviews", "area_change_reviews"),
        ("Supported motion pairs", "supported_pairs"),
        ("Provisional motion pairs", "provisional_pairs"),
        ("Large supported range rates", "range_rate_reviews"),
        ("Review flags", "review_flags"),
        ("Integrity flags", "integrity_flags")
    ]

    for j, (label, key) in enumerate(labels):

        y = 155 + 56 * j

        value = stats[key]

        color = (
            RED
            if key == "integrity_flags" and value
            else ORANGE
            if key in (
                "gap_events",
                "class_changes",
                "box_jump_reviews",
                "area_change_reviews",
                "range_rate_reviews",
                "review_flags"
            ) and value
            else WHITE
        )

        put(
            canvas,
            label,
            (1020, y),
            .58,
            WHITE
        )

        put(
            canvas,
            str(value),
            (1020, y + 26),
            .7,
            color,
            2
        )

    put(
        canvas,
        f"Frame ID: {stats['frame_id']}",
        (24, 720),
        .68,
        CYAN
    )

    put(
        canvas,
        "Green: no temporal flag | Orange: review | Red: integrity flag",
        (24, 785),
        .58
    )

    put(
        canvas,
        "Review flags are not proof of tracking errors.",
        (24, 835),
        .6
    )

    put(
        canvas,
        "Recorded-data research only. No ego-motion compensation or ground-truth accuracy.",
        (24, 877),
        .56
    )

    return canvas


def main():

    started = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "temporal_annotation_summary.json").unlink(
        missing_ok=True
    )

    s60 = read_json(
        BASE
        / "annotation_geometry_validation"
        / "annotation_geometry_summary.json"
    )

    s49 = read_json(
        IDS / "identity_summary.json"
    )

    s50 = read_json(
        MOTION / "trajectory_summary.json"
    )

    require(
        s60["step"] == 60
        and s60["sequence"] == DRIVE.name
        and s60["processed_frames"] == len(frame_ids)
        and s60["video_verified"],
        "Complete Step 60 first"
    )

    require(
        s49["step"] == 49
        and s49["sequence"] == DRIVE.name
        and s49["video_verified"]
        and s50["step"] == 50
        and s50["video_verified"]
        and s49["decoded_video_frames"]
        == s50["decoded_video_frames"]
        == len(frame_ids),
        "Step 49 or Step 50 prerequisite mismatch"
    )

    rows = read_csv(
        IDS / "unique_track_observations.csv"
    )

    registry = read_csv(
        IDS / "track_registry.csv"
    )

    motion = read_csv(
        MOTION / "motion_observations.csv"
    )

    require(
        rows and registry and motion,
        "Missing identity or motion observations"
    )

    require(
        sum(bool(r["unique_id"]) for r in rows)
        == s49["observations"]
        and len(rows) == len(motion)
        == s50["observations"]
        and len(registry)
        == s49["distinct_unique_ids"]
        == s50["tracks"],
        "Input record counts differ"
    )

    columns = tuple(rows[0])

    require(
        Counter(
            tuple(r[k] for k in columns)
            for r in rows
        )
        == Counter(
            tuple(r[k] for k in columns)
            for r in motion
        ),
        "Step 50 source observations differ; rerun Step 50"
    )

    times, timing = get_times(
        frame_ids,
        DRIVE / "velodyne_points" / "timestamps.txt"
    )

    expected, _ = analyze(
        rows,
        times
    )

    first = cv2.imread(
        str(camera_files[frame_ids[0]])
    )

    require(
        first is not None,
        "Cannot read first camera frame"
    )

    height, width = first.shape[:2]

    issues, tracks, metrics, by_frame = audit(
        rows,
        registry,
        motion,
        expected,
        frame_ids,
        width,
        height
    )

    events = defaultdict(list)

    for issue in issues:

        events[issue["frame_id"]].append(issue)

    best = max(
        frame_ids,
        key=lambda f: (
            metrics[f]["integrity_flags"],
            metrics[f]["review_flags"]
        )
    )

    video = OUT / "temporal_annotation_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create temporal QA video"
        )

        for n, fid in enumerate(frame_ids, 1):

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(
                image is not None
                and image.shape[:2] == (height, width),
                f"Invalid camera image: {fid}"
            )

            canvas = dashboard(
                image,
                by_frame[fid],
                events[fid],
                metrics[fid],
                n
            )

            writer.write(canvas)

            if fid == best:

                save_png(
                    OUT / "temporal_annotation_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] {fid} | "
                f"Review: {metrics[fid]['review_flags']} | "
                f"Integrity: {metrics[fid]['integrity_flags']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Temporal QA video frame count mismatch"
    )

    frame_rows = list(metrics.values())

    tracks.sort(
        key=lambda r: r["short_id"]
    )

    write_csv(
        OUT / "temporal_annotation_issues.csv",
        issues,
        ISSUE_COLUMNS
    )

    write_csv(
        OUT / "temporal_annotation_frame_metrics.csv",
        frame_rows,
        list(frame_rows[0])
    )

    write_csv(
        OUT / "temporal_track_metrics.csv",
        tracks,
        list(tracks[0])
    )

    totals = Counter()

    for m in frame_rows:

        totals.update({
            k: v
            for k, v in m.items()
            if k != "frame_id"
        })

    summary = {
        "project": "RoadVision AI",
        "step": 61,
        "sequence": DRIVE.name,
        "processed_frames": len(frame_rows),
        "decoded_video_frames": decoded,
        "video_verified": True,
        "observations": len(rows),
        "distinct_track_ids": len(tracks),

        "tracks_with_gaps": sum(
            t["gap_events"] > 0
            for t in tracks
        ),

        "mixed_class_tracks": sum(
            t["class_changes"] > 0
            for t in tracks
        ),

        "tracks_with_reviews": sum(
            t["review_flags"] > 0
            for t in tracks
        ),

        **{
            k: totals[k]
            for k in (
                "consecutive_pairs",
                "gap_events",
                "missing_span_frames",
                "class_changes",
                "box_jump_reviews",
                "area_change_reviews",
                "supported_pairs",
                "provisional_pairs",
                "range_rate_reviews",
                "unassigned_observations",
                "review_flags",
                "integrity_flags"
            )
        },

        "frames_with_flags": sum(
            m["review_flags"] + m["integrity_flags"] > 0
            for m in frame_rows
        ),

        "temporal_integrity_passed": (
            totals["integrity_flags"] == 0
        ),

        "issue_counts": dict(
            Counter(
                i["issue_code"]
                for i in issues
            )
        ),

        "dashboard_frame": best,

        "timing_source": timing,

        "thresholds": {
            "min_iou": MIN_IOU,
            "center_jump_image_diagonal_fraction": CENTER_JUMP,
            "area_change_factor": AREA_FACTOR,
            "range_rate_review_mps": RANGE_RATE_REVIEW
        },

        "ego_motion_compensated": False,

        "scope": (
            "Sequence-local temporal checks and heuristic review; "
            "not tracking accuracy, absolute speed or driving validation"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "temporal_annotation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 61 TEMPORAL ANNOTATION SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 61 EXECUTION FINISHED")


if __name__ == "__main__":

    main()