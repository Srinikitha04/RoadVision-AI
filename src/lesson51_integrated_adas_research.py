"""RoadVision AI - Step 67: Integrated Offline ADAS Research."""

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
    W, H, BW, BH, BG, PANEL, WHITE, CYAN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require, number
)


BASE = ROOT / "outputs"

OUT = BASE / "integrated_adas_research"
SEG = BASE / "road_segment_centerlines"
QA = BASE / "final_annotation_qa"

PURPLE = (220, 135, 215)
GRAY = (155, 155, 155)

SOURCES = [
    (
        63,
        "object_proximity_analysis",
        "proximity",
        "proximity_category"
    ),
    (
        64,
        "relative_closing_rate",
        "closing_rate",
        "closing_category"
    ),
    (
        65,
        "ttc_proxy_analysis",
        "ttc_proxy",
        "proxy_category"
    ),
    (
        66,
        "road_lane_context",
        "road_lane_context",
        "context_category"
    )
]


def verify_summary(s, step):

    require(
        s["step"] == step
        and s["sequence"] == DRIVE.name
        and s["video_verified"] is True
        and s["processed_frames"]
        == s["decoded_video_frames"]
        == len(frame_ids),
        f"Invalid Step {step} summary"
    )


def compare_rows(earlier, later):

    require(
        earlier and later,
        "Empty observation export"
    )

    fields = tuple(earlier[0])

    require(
        set(fields).issubset(later[0]),
        "Missing inherited columns"
    )

    require(
        Counter(
            tuple(r[k] for k in fields)
            for r in earlier
        )
        ==
        Counter(
            tuple(r[k] for k in fields)
            for r in later
        ),
        "Observation exports do not match"
    )


def check_categories(rows, field, expected):

    actual = Counter(
        r[field] for r in rows
    )

    require(
        actual == Counter(expected),
        f"Category mismatch: {field}"
    )


def add_review_fields(row):

    reasons = []

    if row["road_user_candidate"] == "True":

        if row["proxy_category"] == "short_interval":

            reasons.append("short_range_proxy")

        if row["proximity_category"] in (
            "supported_near",
            "provisional_near"
        ):

            reasons.append(
                row["proximity_category"]
            )

        if row["closing_category"].endswith(
            "_rate_review"
        ):

            reasons.append(
                row["closing_category"]
            )

    return {
        **row,

        "offline_review_selected": bool(reasons),

        "offline_review_reasons": ";".join(reasons)
    }


def frame_metrics(fid, rows, qa):

    p = Counter(
        r["proximity_category"] for r in rows
    )

    c = Counter(
        r["closing_category"] for r in rows
    )

    t = Counter(
        r["proxy_category"] for r in rows
    )

    g = Counter(
        r["context_category"] for r in rows
    )

    eligible = [
        r for r in rows
        if r["proxy_available"] == "True"
    ]

    values = [
        number(r["time_to_zero_range_proxy_s"])
        for r in eligible
    ]

    require(
        all(v is not None and v > 0 for v in values),
        "Invalid proxy value"
    )

    return {

        "frame_id": fid,

        "observations": len(rows),

        "road_users": sum(
            r["road_user_candidate"] == "True"
            for r in rows
        ),

        "supported_near": p["supported_near"],

        "provisional_near": p["provisional_near"],

        "supported_closing": c["supported_closing"],

        "provisional_trends": sum(
            c[k] for k in (
                "provisional_closing",
                "provisional_opening",
                "provisional_small_change"
            )
        ),

        "rate_reviews": (
            c["supported_rate_review"]
            + c["provisional_rate_review"]
        ),

        "available_proxies": len(eligible),

        "short_interval": t["short_interval"],

        "medium_interval": t["medium_interval"],

        "long_interval": t["long_interval"],

        "grid_context": sum(
            r["grid_context_available"] == "True"
            for r in rows
        ),

        "supported_context": sum(
            r["grid_context_available"] == "True"
            and r["position_evidence"] == "supported"
            for r in rows
        ),

        "provisional_context": sum(
            r["grid_context_available"] == "True"
            and r["position_evidence"] == "provisional"
            for r in rows
        ),

        "segment_overlap": g["segment_overlap"],

        "proxy_with_context": sum(
            r["grid_context_available"] == "True"
            for r in eligible
        ),

        "minimum_proxy_s": (
            min(values) if values else ""
        ),

        "offline_review_observations": sum(
            r["offline_review_selected"]
            for r in rows
        ),

        "annotation_qa_priority": qa["priority"],

        "annotation_qa_integrity_flags": int(
            qa["integrity_flags"]
        ),

        "annotation_qa_review_flags": int(
            qa["review_flags"]
        )
    }


def display(v, signed=False):

    v = number(v)

    if v is None:
        return "N/A"

    if signed:
        return f"{v:+.2f}"

    return f"{v:.2f}"


def evidence_color(r):

    if r["range_usable"] != "True":
        return GRAY

    if r["range_status"] == "supported":
        return CYAN

    return PURPLE


def dashboard(
    image, bev, rows, m, n, qa_pending
):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | INTEGRATED ADAS RESEARCH",
        (24, 43),
        .95,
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
            "Road-user observations",
            m["road_users"]
        ),
        (
            "Supported near-range",
            m["supported_near"]
        ),
        (
            "Supported closing",
            m["supported_closing"]
        ),
        (
            "Available time proxies",
            m["available_proxies"]
        ),
        (
            "BEV context observations",
            m["grid_context"]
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
    bev = bev.copy()

    occupied = []

    for r in rows:

        color = evidence_color(r)

        x1, y1, x2, y2 = (
            int(round(float(r[k])))

            for k in (
                "x1", "y1", "x2", "y2"
            )
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"{r['short_id']} "
            f"{r['class']} "
            f"{display(r['range_m'])}m"
        )

        draw_label(
            image,
            label,
            x1,
            y1,
            color,
            occupied
        )

        if r["grid_context_available"] == "True":

            y = int(r["bev_row"])
            x = int(r["bev_col"])

            require(
                0 <= x < BW
                and 0 <= y < BH,
                "Invalid context pixel"
            )

            cv2.circle(
                bev,
                (x, y),
                5,
                color,
                -1,
                cv2.LINE_AA
            )

            put(
                bev,
                r["short_id"],
                (
                    max(0, min(x + 7, BW - 105)),
                    max(12, y - 7)
                ),
                .4,
                color
            )

    put(
        canvas,
        "Camera | associated range",
        (24, 211),
        .65,
        CYAN
    )

    canvas[225:510, 20:985] = fit(
        image,
        965,
        285
    )

    put(
        canvas,
        "Local BEV | surface candidates",
        (1010, 211),
        .65,
        CYAN
    )

    canvas[225:785, 1000:1580] = fit(
        bev,
        580,
        560
    )

    put(
        canvas,
        "Observation evidence | available proxies first",
        (24, 548),
        .65,
        CYAN
    )

    headers = [
        ("ID / class", 24),
        ("Range m", 290),
        ("Rate m/s", 420),
        ("Proxy s", 565),
        ("Grid context", 700)
    ]

    for label, x in headers:

        put(
            canvas,
            label,
            (x, 578),
            .52,
            GRAY
        )

    users = [
        r for r in rows
        if r["road_user_candidate"] == "True"
    ]

    users.sort(
        key=lambda r: (
            r["proxy_available"] != "True",

            number(
                r["time_to_zero_range_proxy_s"]
            ) or float("inf"),

            r["short_id"]
        )
    )

    for j, r in enumerate(users[:8]):

        y = 605 + j * 24

        color = evidence_color(r)

        put(
            canvas,
            f"{r['short_id']} {r['class']}",
            (24, y),
            .47,
            color
        )

        put(
            canvas,
            display(r["range_m"]),
            (290, y),
            .49,
            color
        )

        put(
            canvas,
            display(
                r["closing_rate_mps"],
                True
            ),
            (420, y),
            .49,
            WHITE
        )

        proxy_color = (
            ORANGE
            if r["proxy_category"] == "short_interval"
            else WHITE
        )

        put(
            canvas,
            display(
                r["time_to_zero_range_proxy_s"]
            ),
            (565, y),
            .49,
            proxy_color
        )

        context = r["context_category"].replace(
            "_", " "
        )

        put(
            canvas,
            context,
            (700, y),
            .43,
            WHITE
        )

    put(
        canvas,
        f"Additional observations: {max(0, len(users) - 8)}",
        (24, 809),
        .49,
        GRAY
    )

    qa_status = (
        "MANUAL REVIEW PENDING"
        if qa_pending
        else "SEE QA REPORT"
    )

    put(
        canvas,
        (
            f"Annotation QA: {qa_status} | "
            f"Frame flags: {m['annotation_qa_review_flags']} | "
            f"Offline observation selections: "
            f"{m['offline_review_observations']}"
        ),
        (24, 838),
        .56,
        ORANGE if qa_pending else WHITE
    )

    put(
        canvas,
        "Cyan: supported range | Purple: provisional | Gray: unavailable | Offline only - not collision risk or driving guidance.",
        (24, 873),
        .52,
        WHITE
    )

    return canvas


def main():

    start = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        OUT / "integrated_adas_summary.json"
    ).unlink(missing_ok=True)

    reports = {}

    previous = None

    for step, folder, prefix, field in SOURCES:

        path = BASE / folder

        s = read_json(
            path / f"{prefix}_summary.json"
        )

        verify_summary(s, step)

        source = read_csv(
            path / f"{prefix}_observations.csv"
        )

        require(
            len(source) == s["observations"],
            f"Step {step} count mismatch"
        )

        check_categories(
            source,
            field,
            s[f"{field}_counts"]
        )

        if previous is not None:

            compare_rows(
                previous,
                source
            )

        previous = source

        reports[step] = s

    qa = read_json(
        QA / "final_annotation_qa_summary.json"
    )

    verify_summary(qa, 62)

    queue = read_csv(
        QA / "qa_frame_review_queue.csv"
    )

    by_frame = {
        r["frame_id"]: r
        for r in queue
    }

    require(
        len(by_frame) == len(queue)
        and set(frame_ids).issubset(by_frame),
        "QA queue frame mismatch"
    )

    require(
        sum(
            int(r["integrity_flags"])
            for r in queue
        ) == qa["integrity_flags"]

        and sum(
            int(r["review_flags"])
            for r in queue
        ) == qa["review_flags"],

        "QA queue totals mismatch"
    )

    pending = qa["manual_review_pending"]

    rows = [
        add_review_fields(r)
        for r in previous
    ]

    groups = defaultdict(list)

    keys = set()
    ids = set(frame_ids)

    for r in rows:

        require(
            r["frame_id"] in ids,
            "Unknown frame"
        )

        if r["unique_id"]:

            key = (
                r["frame_id"],
                r["unique_id"]
            )

            require(
                key not in keys,
                "Duplicate observation identity"
            )

            keys.add(key)

        groups[r["frame_id"]].append(r)

    metrics = [
        frame_metrics(
            fid,
            groups[fid],
            by_frame[fid]
        )

        for fid in frame_ids
    ]

    def total(k):

        return sum(
            m[k] for m in metrics
        )

    require(
        total("observations") == len(rows)

        and total("available_proxies")
        == reports[65]["available_proxies"]

        and total("grid_context")
        == reports[66]["grid_context_observations"]

        and total("proxy_with_context")
        == reports[66]["proxy_with_grid_context"],

        "Integrated totals mismatch"
    )

    best = max(
        metrics,

        key=lambda m: (
            m["available_proxies"],
            m["grid_context"]
        )
    )

    video = OUT / "integrated_adas_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create integrated video"
        )

        for n, m in enumerate(metrics, 1):

            fid = m["frame_id"]

            image = cv2.imread(
                str(camera_files[fid])
            )

            bev = cv2.imread(
                str(
                    SEG
                    / "centerline_overlays"
                    / f"{fid}.png"
                )
            )

            require(
                image is not None
                and bev is not None
                and bev.shape == (BH, BW, 3),

                f"Invalid image: {fid}"
            )

            canvas = dashboard(
                image,
                bev,
                groups[fid],
                m,
                n,
                pending
            )

            writer.write(canvas)

            if fid == best["frame_id"]:

                save_png(
                    OUT / "integrated_adas_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] "
                f"{fid} | "
                f"Proxies: {m['available_proxies']} | "
                f"Context: {m['grid_context']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Integrated video frame mismatch"
    )

    selected = [
        r for r in rows
        if r["offline_review_selected"]
    ]

    reason_counts = Counter(
        reason

        for r in selected

        for reason in
        r["offline_review_reasons"].split(";")
    )

    write_csv(
        OUT / "integrated_adas_observations.csv",
        rows,
        list(rows[0])
    )

    write_csv(
        OUT / "integrated_adas_frame_metrics.csv",
        metrics,
        list(metrics[0])
    )

    write_csv(
        OUT / "offline_observation_review.csv",
        selected,
        list(rows[0])
    )

    summary = {

        "project": "RoadVision AI",

        "step": 67,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "integrated_modules": 4,

        "source_alignment_verified": True,

        "observations": len(rows),

        "distinct_track_ids": len({
            r["unique_id"]
            for r in rows
            if r["unique_id"]
        }),

        "road_user_observations": total(
            "road_users"
        ),

        **{
            k: total(k)

            for k in (
                "supported_near",
                "provisional_near",
                "supported_closing",
                "rate_reviews",
                "available_proxies",
                "short_interval",
                "medium_interval",
                "long_interval",
                "grid_context",
                "supported_context",
                "provisional_context",
                "segment_overlap",
                "proxy_with_context",
                "offline_review_observations"
            )
        },

        "offline_review_reason_counts": dict(
            reason_counts
        ),

        "frames_with_offline_review": sum(
            m["offline_review_observations"] > 0
            for m in metrics
        ),

        "annotation_qa_status": qa["qa_status"],

        "annotation_qa_integrity_flags":
            qa["integrity_flags"],

        "annotation_qa_review_flags":
            qa["review_flags"],

        "upstream_manual_review_pending": pending,

        "dashboard_frame": best["frame_id"],

        "ego_motion_compensated": False,

        "semantic_lane_validated": False,

        "collision_risk_estimated": False,

        "scope": (
            "Offline integration of recorded range, "
            "radial rate, time proxy and candidate geometry. "
            "Review reasons overlap and are not collision "
            "hazards or driving warnings."
        ),

        "processing_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    (
        OUT / "integrated_adas_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )

    (
        OUT / "integrated_adas_report.txt"
    ).write_text(

        "ROADVISION AI - OFFLINE ADAS RESEARCH\n"

        + "\n".join(
            f"{k}: {v}"
            for k, v in summary.items()
        )

        + "\n",

        encoding="utf-8"
    )

    print(
        "\n========== STEP 67 INTEGRATED ADAS SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 67 EXECUTION FINISHED")


if __name__ == "__main__":

    main()