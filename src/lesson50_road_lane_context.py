"""RoadVision AI - Step 66: offline road and lane context."""
import json
import math
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv, draw_label
)
from lesson36_birds_eye_view_transformation import (
    W, H, BW, BH, NEAR, FAR, HALF, RES,
    BG, PANEL, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)
from lesson42_annotation_schema_validation import (
    read_json, read_csv, require, number
)

BASE = ROOT / "outputs"
BEV = BASE / "birds_eye_view"
LANE = BASE / "lane_boundary_mapping"
SEG = BASE / "road_segment_centerlines"
PROXY = BASE / "ttc_proxy_analysis"
OUT = BASE / "road_lane_context"

PURPLE = (220, 135, 215)
GRAY = (155, 155, 155)

CATEGORIES = (
    "segment_overlap",
    "no_segment_overlap",
    "no_segment_candidates",
    "position_unavailable",
    "outside_bev",
    "not_camera_visible",
    "bev_unavailable",
    "excluded_class"
)


def checked_summary(folder, name, step):
    s = read_json(folder / name)

    require(
        s["step"] == step
        and s["sequence"] == DRIVE.name
        and s["video_verified"] is True
        and s["processed_frames"]
        == s["decoded_video_frames"]
        == len(frame_ids),
        f"Step {step} validation failed"
    )

    return s


def load_mask(folder, fid):
    path = folder / f"{fid}.png"

    a = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    require(
        a is not None and a.shape == (BH, BW),
        f"Invalid BEV mask: {path}"
    )

    return a > 0


def grid_cell(right, forward):

    if not (
        -HALF <= right < HALF
        and NEAR <= forward < FAR
    ):
        return None

    c = math.floor((right + HALF) / RES)
    r = math.floor((FAR - forward) / RES)

    if 0 <= r < BH and 0 <= c < BW:
        return r, c

    return None


def mask_points(mask):

    r, c = np.nonzero(mask)

    return np.column_stack((
        -HALF + (c + 0.5) * RES,
        FAR - (r + 0.5) * RES
    ))


def nearest_points(point, points):

    if len(points) == 0:
        return ""

    distances = np.sum(
        (points - point) ** 2,
        axis=1
    )

    return round(
        float(np.sqrt(np.min(distances))),
        4
    )


def centerline_edges(features):

    starts, ends = [], []

    for f in features:

        p = np.asarray(
            f["centerline_right_forward_m"],
            dtype=float
        )

        require(
            p.ndim == 2
            and p.shape[1] == 2
            and len(p) >= 2
            and np.isfinite(p).all(),
            "Invalid centerline geometry"
        )

        starts.extend(p[:-1])
        ends.extend(p[1:])

    return (
        np.asarray(starts).reshape(-1, 2),
        np.asarray(ends).reshape(-1, 2)
    )


def nearest_centerline(point, edges):

    a, b = edges

    if not len(a):
        return ""

    v = b - a

    denom = np.sum(v * v, axis=1)

    t = np.divide(
        np.sum((point - a) * v, axis=1),
        denom,
        out=np.zeros(len(a)),
        where=denom > 0
    )

    closest = (
        a + np.clip(t, 0, 1)[:, None] * v
    )

    return nearest_points(point, closest)


def classify(
    row, visible, segment,
    points, edges, plane_status
):

    x = number(row["center_x_m"])
    y = number(row["center_y_m"])

    result = {
        **row,
        "context_category": "position_unavailable",
        "position_evidence": "unavailable",
        "context_right_m": "",
        "context_forward_m": "",
        "bev_row": "",
        "bev_col": "",
        "grid_context_available": False,
        "segment_point_overlap": "",
        "nearest_segment_cell_m": "",
        "nearest_centerline_m": "",
        "nearest_paint_cell_m": "",
        "nearest_surface_edge_cell_m": ""
    }

    if row["road_user_candidate"] != "True":

        result["context_category"] = "excluded_class"

        return result

    status = row["range_status"]

    if (
        row["range_usable"] != "True"
        or status not in ("supported", "provisional")
        or x is None
        or y is None
    ):
        return result

    right, forward = -y, x

    result.update(
        position_evidence=status,
        context_right_m=right,
        context_forward_m=forward
    )

    if plane_status != "estimated":

        result["context_category"] = "bev_unavailable"

        return result

    cell = grid_cell(right, forward)

    if cell is None:

        result["context_category"] = "outside_bev"

        return result

    r, c = cell

    result.update(bev_row=r, bev_col=c)

    if not visible[r, c]:

        result["context_category"] = "not_camera_visible"

        return result

    overlap = bool(segment[r, c])

    if overlap:
        category = "segment_overlap"

    elif len(points[0]):
        category = "no_segment_overlap"

    else:
        category = "no_segment_candidates"

    result.update(
        grid_context_available=True,
        segment_point_overlap=overlap,
        context_category=category
    )

    p = np.array([right, forward])

    result["nearest_segment_cell_m"] = nearest_points(
        p, points[0]
    )

    result["nearest_paint_cell_m"] = nearest_points(
        p, points[1]
    )

    result["nearest_surface_edge_cell_m"] = nearest_points(
        p, points[2]
    )

    result["nearest_centerline_m"] = nearest_centerline(
        p, edges
    )

    return result


def metrics(fid, rows):

    counts = Counter(
        r["context_category"] for r in rows
    )

    valid = [
        r for r in rows
        if r["grid_context_available"]
    ]

    return {
        "frame_id": fid,

        "observations": len(rows),

        "road_user_observations": sum(
            r["road_user_candidate"] == "True"
            for r in rows
        ),

        **{k: counts[k] for k in CATEGORIES},

        "supported_grid_context": sum(
            r["position_evidence"] == "supported"
            for r in valid
        ),

        "provisional_grid_context": sum(
            r["position_evidence"] == "provisional"
            for r in valid
        ),

        "supported_segment_overlap": sum(
            r["position_evidence"] == "supported"
            and r["segment_point_overlap"] is True
            for r in valid
        ),

        "proxy_with_grid_context": sum(
            r["proxy_available"] == "True"
            for r in valid
        )
    }


def color_for(r):

    if not r["grid_context_available"]:
        return GRAY

    if r["position_evidence"] == "supported":
        return CYAN

    return PURPLE


def dashboard(image, overlay, rows, m, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | ROAD & LANE CONTEXT",
        (24, 43), .96, WHITE, 2
    )

    put(
        canvas,
        f"Frame {n}/{len(frame_ids)}",
        (1370, 43), .67, CYAN
    )

    cards = [
        (
            "Road-user observations",
            m["road_user_observations"]
        ),
        (
            "Supported context",
            m["supported_grid_context"]
        ),
        (
            "Provisional context",
            m["provisional_grid_context"]
        ),
        (
            "Segment point overlaps",
            m["segment_overlap"]
        ),
        (
            "Proxy with context",
            m["proxy_with_grid_context"]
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
            canvas, label,
            (x + 12, 97),
            .56, CYAN
        )

        put(
            canvas, value,
            (x + 12, 145),
            1.05, WHITE, 2
        )

    image = image.copy()
    overlay = overlay.copy()

    occupied = []

    for r in rows:

        color = color_for(r)

        x1, y1, x2, y2 = (
            int(round(float(r[k])))
            for k in ("x1", "y1", "x2", "y2")
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = r["context_category"].replace("_", " ")

        draw_label(
            image,
            f"{r['short_id']} {label}",
            x1, y1,
            color,
            occupied
        )

        if r["grid_context_available"]:

            p = (r["bev_col"], r["bev_row"])

            cv2.circle(
                overlay,
                p,
                5,
                color,
                -1,
                cv2.LINE_AA
            )

            put(
                overlay,
                r["short_id"],
                (
                    max(0, min(p[0] + 7, BW - 105)),
                    max(12, p[1] - 7)
                ),
                .39,
                color
            )

    put(
        canvas,
        "Recorded camera | point context",
        (24, 215), .68, CYAN
    )

    canvas[235:595, 20:970] = fit(
        image, 950, 360
    )

    put(
        canvas,
        "Local BEV | candidate strips and associated points",
        (1000, 215), .58, CYAN
    )

    canvas[235:785, 995:1580] = fit(
        overlay, 585, 550
    )

    put(
        canvas,
        "Current frame context audit",
        (24, 635), .70, CYAN
    )

    audit = [
        f"No segment overlap: {m['no_segment_overlap']}",
        f"No segment candidates: {m['no_segment_candidates']}",
        f"Unavailable position: {m['position_unavailable']}",
        f"Outside BEV: {m['outside_bev']}",
        (
            "Not camera visible / BEV unavailable: "
            f"{m['not_camera_visible']} / {m['bev_unavailable']}"
        )
    ]

    for j, label in enumerate(audit):

        put(
            canvas,
            label,
            (24, 665 + 28 * j),
            .57,
            WHITE
        )

    put(
        canvas,
        "Cyan points: supported | Purple points: provisional | Green strips: surface candidates",
        (24, 830), .55, WHITE
    )

    put(
        canvas,
        "OFFLINE RESEARCH ONLY | Point overlap is not lane occupancy, drivable space or guidance.",
        (24, 870), .56, WHITE
    )

    return canvas


def main():

    started = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "road_lane_context_summary.json").unlink(
        missing_ok=True
    )

    s52 = checked_summary(
        BEV,
        "bev_summary.json",
        52
    )

    s54 = checked_summary(
        LANE,
        "lane_boundary_summary.json",
        54
    )

    s55 = checked_summary(
        SEG,
        "road_segment_summary.json",
        55
    )

    s65 = checked_summary(
        PROXY,
        "ttc_proxy_summary.json",
        65
    )

    require(
        s52["grid_width"] == BW
        and s52["grid_height"] == BH
        and s52["forward_range_m"] == [NEAR, FAR]
        and s52["right_range_m"] == [-HALF, HALF]
        and all(
            s["meters_per_pixel"] == RES
            for s in (s52, s54, s55)
        ),
        "BEV grid configuration mismatch"
    )

    source = read_csv(
        PROXY / "ttc_proxy_observations.csv"
    )

    require(
        source
        and len(source) == s65["observations"],
        "Observation count mismatch"
    )

    require(
        sum(
            r["proxy_available"] == "True"
            for r in source
        ) == s65["available_proxies"],
        "Proxy count mismatch"
    )

    groups = defaultdict(list)
    features = defaultdict(list)

    ids = set(frame_ids)

    for r in source:

        require(
            r["frame_id"] in ids,
            "Unknown observation frame"
        )

        groups[r["frame_id"]].append(r)

    vectors = read_json(
        SEG / "road_segment_vectors.json"
    )

    require(
        vectors["sequence"] == DRIVE.name
        and len(vectors["features"])
        == s55["segment_candidates"],
        "Road segment vector mismatch"
    )

    for f in vectors["features"]:

        require(
            f["frame_id"] in ids,
            "Unknown segment frame"
        )

        features[f["frame_id"]].append(f)

    plane_rows = read_csv(
        BEV / "bev_frame_metrics.csv"
    )

    planes = {
        r["frame_id"]: r["plane_status"]
        for r in plane_rows
    }

    require(
        set(planes) == ids
        and len(plane_rows) == len(ids),
        "BEV metrics mismatch"
    )

    rows = []
    frame_rows = []

    video = OUT / "road_lane_context_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    best = None
    best_score = (-1, -1)

    try:

        require(
            writer.isOpened(),
            "Cannot create context video"
        )

        for n, fid in enumerate(frame_ids, 1):

            visible = load_mask(
                BEV / "visibility_masks",
                fid
            )

            segment = load_mask(
                SEG / "segment_masks",
                fid
            )

            paint = load_mask(
                LANE / "paint_masks",
                fid
            )

            edge = load_mask(
                LANE / "surface_edge_masks",
                fid
            )

            require(
                not np.any(segment & ~visible),
                f"Segment mask outside visible grid: {fid}"
            )

            require(
                bool(segment.any()) == bool(features[fid]),
                f"Segment/vector mismatch: {fid}"
            )

            points = tuple(
                mask_points(a)
                for a in (segment, paint, edge)
            )

            edges = centerline_edges(
                features[fid]
            )

            current = [
                classify(
                    r,
                    visible,
                    segment,
                    points,
                    edges,
                    planes[fid]
                )

                for r in groups[fid]
            ]

            m = metrics(fid, current)

            rows.extend(current)
            frame_rows.append(m)

            image = cv2.imread(
                str(camera_files[fid])
            )

            overlay = cv2.imread(
                str(
                    SEG
                    / "centerline_overlays"
                    / f"{fid}.png"
                )
            )

            require(
                image is not None
                and overlay is not None
                and overlay.shape == (BH, BW, 3),
                f"Invalid images: {fid}"
            )

            canvas = dashboard(
                image,
                overlay,
                current,
                m,
                n
            )

            writer.write(canvas)

            score = (
                m["supported_grid_context"],
                m["proxy_with_grid_context"]
            )

            if score > best_score:

                best_score = score
                best = fid

                save_png(
                    OUT / "road_lane_context_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] "
                f"{fid} | Supported context: "
                f"{m['supported_grid_context']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Video frame count mismatch"
    )

    counts = Counter(
        r["context_category"]
        for r in rows
    )

    require(
        len(rows) == len(source)
        and sum(counts[k] for k in CATEGORIES) == len(rows),
        "Context category count mismatch"
    )

    valid = [
        r for r in rows
        if r["grid_context_available"]
    ]

    separate = [
        r for r in valid
        if r["proxy_available"] == "True"
    ]

    write_csv(
        OUT / "road_lane_context_observations.csv",
        rows,
        list(rows[0])
    )

    write_csv(
        OUT / "road_lane_context_frame_metrics.csv",
        frame_rows,
        list(frame_rows[0])
    )

    write_csv(
        OUT / "proxy_context_observations.csv",
        separate,
        list(rows[0])
    )

    summary = {
        "project": "RoadVision AI",
        "step": 66,
        "sequence": DRIVE.name,
        "processed_frames": len(frame_rows),
        "decoded_video_frames": decoded,
        "video_verified": True,
        "observations": len(rows),

        "context_category_counts": {
            k: counts[k]
            for k in CATEGORIES
        },

        "grid_context_observations": len(valid),

        **{
            k: sum(m[k] for m in frame_rows)

            for k in (
                "supported_grid_context",
                "provisional_grid_context",
                "supported_segment_overlap",
                "proxy_with_grid_context"
            )
        },

        "frames_with_grid_context": sum(
            m["supported_grid_context"]
            + m["provisional_grid_context"] > 0
            for m in frame_rows
        ),

        "dashboard_frame": best,
        "meters_per_pixel": RES,
        "ego_motion_compensated": False,
        "semantic_lane_validated": False,

        "upstream_manual_review_pending":
            s65["upstream_manual_review_pending"],

        "scope": (
            "Sensor-local associated LiDAR median positions "
            "and candidate geometry; not object footprints, "
            "confirmed lane occupancy, clearance or driving guidance"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (
        OUT / "road_lane_context_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 66 ROAD & LANE CONTEXT SUMMARY =========="
    )

    for k, v in summary.items():
        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 66 EXECUTION FINISHED")


if __name__ == "__main__":
    main()