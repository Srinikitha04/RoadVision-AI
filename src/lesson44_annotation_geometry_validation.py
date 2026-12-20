"""RoadVision AI - Step 60: annotation geometry and overlap validation."""

import json
import time
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    FAR, HALF, RES, BW, BH, W, H,
    BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson41_gis_mapping import local_pixels

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require
)


BASE = ROOT / "outputs"

OUT = BASE / "annotation_geometry_validation"

MASKS = (
    BASE / "road_segment_centerlines" / "segment_masks"
)


SAME_CLASS_IOU = .70
CROSS_CLASS_IOU = .85

LINE_ANGLE_DEG = 8.0
LINE_DISTANCE_M = .20
LINE_OVERLAP = .75

EPS = 1e-8

RED = (65, 75, 245)
YELLOW = (55, 220, 255)


# ==================================================
# BOUNDING BOX INTERSECTION OVER UNION
# ==================================================

def iou(a, b):

    a = np.asarray(a, float)
    b = np.asarray(b, float)

    wh = np.maximum(

        0,

        np.minimum(a[2:], b[2:])
        - np.maximum(a[:2], b[:2])
    )

    intersection = float(np.prod(wh))

    union = float(

        np.prod(a[2:] - a[:2])

        + np.prod(b[2:] - b[:2])

        - intersection
    )

    return intersection / union if union > 0 else 0.0


# ==================================================
# CAMERA ANNOTATION OVERLAP CHECKER
# ==================================================

def camera_overlap(rows):

    flagged = set()

    events = []

    boxes = [

        np.array([
            float(r[k])
            for k in ("x1", "y1", "x2", "y2")
        ])

        for r in rows
    ]

    for i, j in combinations(range(len(rows)), 2):

        a, b = rows[i], rows[j]

        score = iou(boxes[i], boxes[j])

        same = a["class"] == b["class"]

        threshold = (

            SAME_CLASS_IOU

            if same

            else CROSS_CLASS_IOU
        )

        if score >= threshold:

            flagged.update((i, j))

            events.append((

                i,

                j,

                score,

                "same_class_box_overlap"

                if same

                else "cross_class_box_overlap"
            ))

    return flagged, events


# ==================================================
# NEAR-DUPLICATE GIS LINE DETECTION
# ==================================================

def line_pairs(items):

    groups = defaultdict(list)

    for i, item in enumerate(items):

        groups[item["properties"]["type"]].append(i)

    result = []

    for ids in groups.values():

        if len(ids) < 2:

            continue

        p = np.asarray(

            [
                items[i]["coordinates"]
                for i in ids
            ],

            float
        )

        v = p[:, 1] - p[:, 0]

        lengths = np.linalg.norm(
            v,
            axis=1
        )

        valid = lengths > EPS

        u = v / np.maximum(
            lengths,
            EPS
        )[:, None]

        normal = np.column_stack(

            (
                -u[:, 1],
                u[:, 0]
            )
        )

        for i in range(len(ids) - 1):

            if not valid[i]:

                continue

            j = np.arange(
                i + 1,
                len(ids)
            )

            dot = np.abs(
                u[j] @ u[i]
            )

            close = (

                valid[j]

                & (
                    dot >= np.cos(
                        np.deg2rad(LINE_ANGLE_DEG)
                    )
                )
            )

            j = j[close]

            if not len(j):

                continue

            delta = p[j] - p[i, 0]

            perp = np.max(

                np.abs(delta @ normal[i]),

                axis=1
            )

            along = delta @ u[i]

            overlap = np.maximum(

                0,

                np.minimum(
                    lengths[i],
                    along.max(axis=1)
                )

                - np.maximum(
                    0,
                    along.min(axis=1)
                )
            )

            fraction = overlap / np.maximum(

                lengths[i],

                lengths[j]
            )

            good = (

                (perp <= LINE_DISTANCE_M)

                & (fraction >= LINE_OVERLAP)
            )

            for k, dist, frac in zip(

                j[good],

                perp[good],

                fraction[good]
            ):

                result.append((

                    ids[i],

                    ids[int(k)],

                    float(dist),

                    float(frac)
                ))

    return result


# ==================================================
# POLYGON AREA CALCULATION
# ==================================================

def polygon_area(p):

    a = np.asarray(p, float)

    q = a - a[0]

    return abs(

        float(

            np.sum(

                q[:-1, 0] * q[1:, 1]

                - q[1:, 0] * q[:-1, 1]
            )
        )

    ) / 2


def cross(a, b):

    return (

        a[..., 0] * b[..., 1]

        - a[..., 1] * b[..., 0]
    )


# ==================================================
# POLYGON SELF-INTERSECTION DETECTION
# ==================================================

def self_intersects(p):

    p = np.asarray(p, float)

    a, b = p[:-1], p[1:]

    n = len(a)

    for i in range(n):

        j = np.arange(i + 2, n)

        if i == 0:

            j = j[j != n - 1]

        if not len(j):

            continue

        lo = np.maximum(

            np.minimum(a[i], b[i]),

            np.minimum(a[j], b[j])
        )

        hi = np.minimum(

            np.maximum(a[i], b[i]),

            np.maximum(a[j], b[j])
        )

        j = j[

            np.all(

                lo <= hi + EPS,

                axis=1
            )
        ]

        if not len(j):

            continue

        o1 = cross(

            b[i] - a[i],

            a[j] - a[i]
        )

        o2 = cross(

            b[i] - a[i],

            b[j] - a[i]
        )

        o3 = cross(

            b[j] - a[j],

            a[i] - a[j]
        )

        o4 = cross(

            b[j] - a[j],

            b[i] - a[j]
        )

        same1 = (

            ((o1 > EPS) & (o2 > EPS))

            | ((o1 < -EPS) & (o2 < -EPS))
        )

        same2 = (

            ((o3 > EPS) & (o4 > EPS))

            | ((o3 < -EPS) & (o4 < -EPS))
        )

        if np.any(~same1 & ~same2):

            return True

    return False


# ==================================================
# POLYGON TO GRID RASTERIZATION
# ==================================================

def strip_intervals(p):

    a = np.asarray(p, float)

    grid = np.column_stack((

        (a[:, 0] + HALF) / RES,

        (FAR - a[:, 1]) / RES
    ))

    g = np.rint(grid).astype(int)

    if not np.allclose(

        grid,

        g,

        atol=1e-5,

        rtol=0
    ):

        return None

    if (

        np.any(g < 0)

        or np.any(g[:, 0] > BW)

        or np.any(g[:, 1] > BH)
    ):

        return None

    hits = defaultdict(list)

    for (x1, y1), (x2, y2) in zip(

        g[:-1],

        g[1:]
    ):

        if x1 == x2:

            for row in range(

                min(y1, y2),

                max(y1, y2)
            ):

                hits[row].append(int(x1))

        elif y1 != y2:

            return None

    intervals = {}

    for row, xs in hits.items():

        xs.sort()

        if len(xs) % 2:

            return None

        spans = [

            (a, b)

            for a, b in zip(xs[::2], xs[1::2])

            if b > a
        ]

        if spans:

            intervals[row] = spans

    return intervals


# ==================================================
# CENTERLINE CONTAINMENT VALIDATION
# ==================================================

def centerline_outside(points, spans):

    p = np.asarray(points, float)

    samples = []

    for a, b in zip(p[:-1], p[1:]):

        n = max(

            2,

            int(

                np.ceil(
                    np.linalg.norm(b - a) / (RES / 2)
                )

            ) + 1
        )

        samples.extend(

            np.linspace(a, b, n)
        )

    if not samples:

        return True

    for x, y in samples:

        col = (x + HALF) / RES

        row = (FAR - y) / RES

        rows = {

            int(np.floor(row + EPS)),

            int(np.floor(row - EPS))
        }

        inside = any(

            a - EPS <= col <= b + EPS

            for r in rows

            for a, b in spans.get(r, [])
        )

        if not inside:

            return True

    return False


# ==================================================
# ISSUE REPORTING
# ==================================================

def add_issue(
    issues,
    fid,
    source,
    code,
    a,
    b="",
    severity="review",
    value="",
    detail=""
):

    issues.append({

        "frame_id": fid,

        "source": source,

        "issue_code": code,

        "record_id": a,

        "related_record_id": b,

        "severity": severity,

        "value": value,

        "detail": detail
    })


# ==================================================
# ROAD SEGMENT GEOMETRY QUALITY CHECKER
# ==================================================

def audit_polygons(
    fid,
    polygons,
    centers,
    source_mask,
    issues
):

    owner = np.zeros(
        (BH, BW),
        np.int32
    )

    records = []

    bad = set()

    center_groups = defaultdict(list)

    for item in centers:

        center_groups[
            item["properties"]["source_id"]
        ].append(item)

    seen = set()

    for index, item in enumerate(polygons, 1):

        props = item["properties"]

        sid = props["source_id"]

        rid = item["id"]

        seen.add(sid)

        ring = np.asarray(

            item["coordinates"][0],

            float
        )

        area = polygon_area(ring)

        codes = []

        if (

            len(ring) < 4

            or not np.array_equal(ring[0], ring[-1])

            or len(np.unique(ring[:-1], axis=0))

            != len(ring) - 1

            or area <= EPS
        ):

            codes.append(
                "degenerate_or_repeated_polygon_vertex"
            )

        elif self_intersects(ring):

            codes.append(
                "polygon_self_intersection"
            )

        if not np.isclose(

            area,

            float(props["support_area_m2"]),

            atol=.001,

            rtol=0
        ):

            codes.append(
                "polygon_area_mismatch"
            )

        spans = strip_intervals(ring)

        cells = 0

        overlap = 0

        if not spans:

            codes.append("invalid_grid_strip")

        else:

            for row, parts in spans.items():

                for a, b in parts:

                    cells += b - a

                    overlap += int(

                        np.count_nonzero(
                            owner[row, a:b]
                        )
                    )

                    owner[row, a:b] = index

            if not np.isclose(

                cells * RES ** 2,

                area,

                atol=.001,

                rtol=0
            ):

                codes.append(
                    "polygon_raster_area_mismatch"
                )

            if overlap:

                codes.append(
                    "road_segment_cell_overlap"
                )

        matches = center_groups[sid]

        if len(matches) != 1:

            codes.append(
                "centerline_pair_count_mismatch"
            )

        elif spans and centerline_outside(

            matches[0]["coordinates"],

            spans
        ):

            codes.append(
                "centerline_sample_outside_segment"
            )

        for code in codes:

            add_issue(

                issues,

                fid,

                "road_segments",

                code,

                rid,

                severity="error",

                value=(
                    overlap
                    if code == "road_segment_cell_overlap"
                    else ""
                )
            )

        if codes:

            bad.add(rid)

        records.append({

            "frame_id": fid,

            "segment_id": sid,

            "polygon_area_m2": round(area, 4),

            "raster_cells": cells,

            "overlap_cells": overlap,

            "geometry_passed": not codes,

            "issue_codes": "|".join(codes)
        })


    # Unpaired centerlines

    for sid, group in center_groups.items():

        if sid not in seen:

            for item in group:

                add_issue(

                    issues,

                    fid,

                    "centerlines",

                    "orphan_centerline",

                    item["id"],

                    severity="error"
                )


    # Original LiDAR-supported mask comparison

    missing = int(

        np.count_nonzero(

            source_mask

            & (owner == 0)
        )
    )

    extra = int(

        np.count_nonzero(

            ~source_mask

            & (owner > 0)
        )
    )

    if missing or extra:

        add_issue(

            issues,

            fid,

            "road_segments",

            "segment_mask_reconstruction_mismatch",

            fid,

            severity="error",

            value=missing + extra,

            detail=(
                f"missing_cells={missing}; "
                f"extra_cells={extra}"
            )
        )

    return records, bad, missing, extra


# ==================================================
# PROFESSIONAL GEOMETRY QA DASHBOARD
# ==================================================

def dashboard(
    image,
    tracks,
    flagged_tracks,
    lines,
    flagged_lines,
    polygons,
    bad_polygons,
    centers,
    stats,
    n
):

    canvas = np.full(

        (H, W, 3),

        BG,

        np.uint8
    )

    put(

        canvas,

        "ROADVISION AI | ANNOTATION GEOMETRY & OVERLAP VALIDATION",

        (24, 42),

        .82,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame {n}/{len(frame_ids)}",

        (1370, 42),

        .70,

        CYAN
    )

    for i, row in enumerate(tracks):

        x1, y1, x2, y2 = [

            int(float(row[k]))

            for k in ("x1", "y1", "x2", "y2")
        ]

        color = (

            ORANGE

            if i in flagged_tracks

            else GREEN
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

            row["short_id"],

            (x1, max(y1 - 5, 14)),

            .4,

            color
        )

    put(

        canvas,

        "Tracking bounding box overlap review",

        (24, 93),

        .65,

        CYAN
    )

    canvas[113:510, 18:914] = fit(

        image,

        896,

        397
    )

    put(

        canvas,

        "Current frame geometry audit",

        (24, 548),

        .70,

        CYAN
    )

    labels = [

        (
            "Camera overlap review pairs",
            stats["camera_overlap_pairs"]
        ),

        (
            "Near-overlapping GIS line pairs",
            stats["near_duplicate_line_pairs"]
        ),

        (
            "Segment polygons checked",
            stats["polygons_checked"]
        ),

        (
            "Geometry integrity flags",
            stats["geometry_integrity_flags"]
        ),

        (
            "Mask difference cells",
            stats["mask_difference_cells"]
        )
    ]

    for i, (label, value) in enumerate(labels):

        put(

            canvas,

            f"{label}: {value}",

            (24, 590 + 47 * i),

            .64,

            RED if i >= 3 and value

            else ORANGE if i < 2 and value

            else WHITE
        )

    view = np.full(

        (BH, BW, 3),

        BG,

        np.uint8
    )

    for i, item in enumerate(lines):

        cv2.polylines(

            view,

            [local_pixels(item["coordinates"])],

            False,

            ORANGE if i in flagged_lines

            else (90, 85, 70),

            1,

            cv2.LINE_AA
        )

    for item in polygons:

        cv2.polylines(

            view,

            [local_pixels(item["coordinates"][0])],

            True,

            RED if item["id"] in bad_polygons

            else GREEN,

            2,

            cv2.LINE_AA
        )

    for item in centers:

        cv2.polylines(

            view,

            [local_pixels(item["coordinates"])],

            False,

            YELLOW,

            1,

            cv2.LINE_AA
        )

    put(

        canvas,

        "Local GIS geometry review",

        (945, 93),

        .65,

        CYAN
    )

    canvas[113:826, 936:1582] = fit(

        view,

        646,

        713
    )

    put(

        canvas,

        "Orange: overlap review | Green: segment outlines | "

        "Red: geometry flags | Yellow: centerlines",

        (24, 851),

        .52
    )

    put(

        canvas,

        "Threshold-based review; overlap can be legitimate. "

        "No automatic deletion or semantic validation.",

        (24, 882),

        .56
    )

    return canvas


# ==================================================
# MAIN GEOMETRY VALIDATION PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    validate_sequence()

    s = read_json(

        BASE

        / "annotation_completeness"

        / "annotation_completeness_summary.json"
    )

    require(

        s["step"] == 59

        and s["sequence"] == DRIVE.name

        and s["video_verified"]

        and s["processed_frames"] == len(frame_ids),

        "Step 59 input incomplete"
    )

    detections = defaultdict(list)

    tracks = defaultdict(list)

    gis = defaultdict(list)

    for row in read_csv(

        BASE

        / "sequential_perception"

        / "object_detections.csv"
    ):

        detections[row["frame_id"]].append(row)

    for row in read_csv(

        BASE

        / "unique_tracking_ids"

        / "unique_track_observations.csv"
    ):

        tracks[row["frame_id"]].append(row)

    data = read_json(

        BASE

        / "gis_mapping"

        / "gis_local_features.json"
    )

    for item in data["records"]:

        if item["layer"] in (

            "lane_boundary_lines",

            "road_segments",

            "centerlines"
        ):

            gis[

                item["properties"]["frame_id"]

            ].append(item)

    del data

    OUT.mkdir(

        parents=True,

        exist_ok=True
    )

    (OUT / "annotation_geometry_summary.json").unlink(

        missing_ok=True
    )

    writer = cv2.VideoWriter(

        str(OUT / "annotation_geometry_video.mp4"),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    issues = []

    metrics = []

    polygon_rows = []

    try:

        require(

            writer.isOpened(),

            "Cannot create geometry QA video"
        )

        for n, fid in enumerate(frame_ids, 1):

            start = len(issues)

            count_pairs = 0

            flagged_tracks = set()

            for source, rows, id_key in (

                (
                    "detections",
                    detections[fid],
                    "object_id"
                ),

                (
                    "tracking",
                    tracks[fid],
                    "unique_id"
                )
            ):

                marked, pairs = camera_overlap(rows)

                if source == "tracking":

                    flagged_tracks = marked

                count_pairs += len(pairs)

                for i, j, score, code in pairs:

                    add_issue(

                        issues,

                        fid,

                        source,

                        code,

                        rows[i].get(id_key) or str(i),

                        rows[j].get(id_key) or str(j),

                        value=round(score, 4)
                    )

            lines = [

                f for f in gis[fid]

                if f["layer"] == "lane_boundary_lines"
            ]

            polygons = [

                f for f in gis[fid]

                if f["layer"] == "road_segments"
            ]

            centers = [

                f for f in gis[fid]

                if f["layer"] == "centerlines"
            ]

            pairs = line_pairs(lines)

            flagged_lines = set()

            for i, j, dist, frac in pairs:

                flagged_lines.update((i, j))

                add_issue(

                    issues,

                    fid,

                    "lane_boundary_lines",

                    "near_duplicate_line",

                    lines[i]["id"],

                    lines[j]["id"],

                    value=round(frac, 4),

                    detail=(
                        f"max_perpendicular_distance_m={dist:.4f}"
                    )
                )

            mask = cv2.imread(

                str(MASKS / f"{fid}.png"),

                cv2.IMREAD_GRAYSCALE
            )

            require(

                mask is not None

                and mask.shape == (BH, BW),

                f"Invalid segment mask: {fid}"
            )

            p_rows, bad, missing, extra = audit_polygons(

                fid,

                polygons,

                centers,

                mask > 0,

                issues
            )

            polygon_rows.extend(p_rows)

            errors = sum(

                f["severity"] == "error"

                for f in issues[start:]
            )

            stats = {

                "frame_id": fid,

                "camera_overlap_pairs": count_pairs,

                "gis_lines_checked": len(lines),

                "near_duplicate_line_pairs": len(pairs),

                "polygons_checked": len(polygons),

                "polygons_flagged": len(bad),

                "geometry_integrity_flags": errors,

                "mask_difference_cells": missing + extra
            }

            metrics.append(stats)

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(

                image is not None,

                f"Unreadable frame: {fid}"
            )

            canvas = dashboard(

                image,

                tracks[fid],

                flagged_tracks,

                lines,

                flagged_lines,

                polygons,

                bad,

                centers,

                stats,

                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUT / "annotation_geometry_dashboard.png",

                    canvas
                )

            print(

                f"[{n}/{len(frame_ids)}] {fid} | "

                f"errors: {errors} | "

                f"box pairs: {count_pairs} | "

                f"line pairs: {len(pairs)}"
            )

    finally:

        writer.release()


    # ==============================================
    # OUTPUT VIDEO VERIFICATION
    # ==============================================

    decoded = verify_video(

        OUT / "annotation_geometry_video.mp4"
    )

    require(

        decoded == len(frame_ids),

        "Geometry QA video mismatch"
    )


    # ==============================================
    # EXPORT QUALITY REPORTS
    # ==============================================

    write_csv(

        OUT / "annotation_geometry_frame_metrics.csv",

        metrics,

        list(metrics[0])
    )

    write_csv(

        OUT / "annotation_geometry_issues.csv",

        issues,

        [
            "frame_id",
            "source",
            "issue_code",
            "record_id",
            "related_record_id",
            "severity",
            "value",
            "detail"
        ]
    )

    write_csv(

        OUT / "annotation_polygon_metrics.csv",

        polygon_rows,

        [
            "frame_id",
            "segment_id",
            "polygon_area_m2",
            "raster_cells",
            "overlap_cells",
            "geometry_passed",
            "issue_codes"
        ]
    )


    # ==============================================
    # FINAL GEOMETRY QUALITY SUMMARY
    # ==============================================

    errors = sum(

        f["severity"] == "error"

        for f in issues
    )

    summary = {

        "project": "RoadVision AI",

        "step": 60,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "camera_overlap_pairs": sum(

            m["camera_overlap_pairs"]

            for m in metrics
        ),

        "gis_lines_checked": sum(

            m["gis_lines_checked"]

            for m in metrics
        ),

        "near_duplicate_line_pairs": sum(

            m["near_duplicate_line_pairs"]

            for m in metrics
        ),

        "polygons_checked": len(polygon_rows),

        "polygons_flagged": sum(

            not p["geometry_passed"]

            for p in polygon_rows
        ),

        "mask_difference_cells": sum(

            m["mask_difference_cells"]

            for m in metrics
        ),

        "geometry_integrity_flags": errors,

        "review_pair_flags": len(issues) - errors,

        "geometry_integrity_passed": errors == 0,

        "issue_counts": dict(

            Counter(

                f["issue_code"]

                for f in issues
            )
        ),

        "thresholds": {

            "same_class_iou": SAME_CLASS_IOU,

            "cross_class_iou": CROSS_CLASS_IOU,

            "line_angle_deg": LINE_ANGLE_DEG,

            "line_distance_m": LINE_DISTANCE_M,

            "line_overlap_fraction": LINE_OVERLAP
        },

        "scope":

            "Local grid polygon and sampled centerline checks; "

            "pairwise review, not true annotation accuracy "

            "or full GIS topology validation",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    (OUT / "annotation_geometry_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(

        "\n========== STEP 60 ANNOTATION GEOMETRY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 60 EXECUTION FINISHED")


if __name__ == "__main__":

    main()