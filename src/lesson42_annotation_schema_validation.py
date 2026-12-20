"""RoadVision AI - Step 58: annotation schema and data integrity audit."""

import csv
import json
import math
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, CLASSES, camera_files,
    frame_ids, validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    NEAR, FAR, HALF, W, H,
    BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)


BASE = ROOT / "outputs"

GIS = BASE / "gis_mapping"

OUT = BASE / "annotation_schema_validation"


TYPES = {
    "surface_outlines": "MultiLineString",
    "lane_boundary_lines": "LineString",
    "road_segments": "Polygon",
    "centerlines": "LineString",
    "road_markings": "MultiLineString"
}


SOURCES = (
    "detections",
    "tracked_observations",
    "local_gis",
    "geographic_gis",
    "gps_positions"
)


RED = (70, 75, 245)


# ==================================================
# VALIDATION UTILITIES
# ==================================================

def require(ok, msg):

    if not ok:
        raise RuntimeError(msg)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:

        return list(csv.DictReader(f))


def number(v):

    try:

        x = float(v)

        return x if math.isfinite(x) else None

    except (ValueError, TypeError, OverflowError):

        return None


def integer(v):

    x = number(v)

    return x is not None and x.is_integer()


# ==================================================
# CAMERA ANNOTATION VALIDATION
# ==================================================

def check_camera(row, size, tracking):

    issues = []

    fid = row.get("frame_id", "")

    if not fid or size is None:

        issues.append("unknown_frame")

    if row.get("class") not in CLASSES:

        issues.append("invalid_class")

    conf = number(
        row.get("confidence")
    )

    if conf is None or not 0 <= conf <= 1:

        issues.append("invalid_confidence")

    box = [

        number(row.get(k))

        for k in ("x1", "y1", "x2", "y2")
    ]

    if any(
        v is None or not v.is_integer()
        for v in box
    ):

        issues.append("invalid_box_coordinates")

    else:

        x1, y1, x2, y2 = box

        if x2 <= x1 or y2 <= y1:

            issues.append("invalid_box_order")

        if size is not None:

            w, h = size

            if not (

                0 <= x1 < w

                and 0 <= x2 < w

                and 0 <= y1 < h

                and 0 <= y2 < h
            ):

                issues.append("box_outside_image")


    # Tracking identity validation

    if tracking:

        tid = row.get("track_id")

        uid = row.get("unique_id")

        if tid is None or uid is None:

            issues.append("missing_tracking_fields")

        elif tid != "" and (

            not integer(tid)

            or number(tid) < 0

            or not uid.strip()
        ):

            issues.append("invalid_track_identity")

        elif tid == "" and uid != "":

            issues.append("inconsistent_track_identity")

    else:

        oid = row.get("object_id")

        if not integer(oid) or number(oid) < 1:

            issues.append("invalid_object_id")


    # LiDAR distance validation

    status = row.get(

        "range_status"

        if tracking

        else "status"
    )

    distance = number(
        row.get("range_m")
    )

    if status not in (

        "supported",

        "provisional",

        "unavailable"
    ):

        issues.append("invalid_range_status")

    elif status == "unavailable":

        if row.get("range_m") != "":

            issues.append("unexpected_unavailable_range")

    elif distance is None or distance <= 0:

        issues.append("invalid_available_range")

    pts = row.get("lidar_points")

    if not integer(pts) or number(pts) < 0:

        issues.append("invalid_lidar_point_count")

    return sorted(set(issues))


# ==================================================
# GIS GEOMETRY VALIDATION
# ==================================================

def check_geometry(kind, coords, layer, geographic):

    expected = (

        "Point"

        if layer == "gps_positions"

        else TYPES.get(layer)
    )

    if expected is None or kind != expected:

        return ["unexpected_geometry_type"]

    if kind == "Point":

        lines = [[coords]]

    elif kind == "LineString":

        lines = [coords]

    else:

        lines = coords

    if not isinstance(lines, list) or not lines:

        return ["empty_geometry"]

    issues = set()

    closed = (

        kind == "Polygon"

        or layer in (
            "surface_outlines",
            "road_markings"
        )
    )

    for line in lines:

        try:

            p = np.asarray(line)

            if (

                p.ndim != 2

                or p.shape[1] != 2

                or p.dtype.kind not in "iuf"
            ):

                issues.add("invalid_coordinate_structure")

                continue

            minimum = (

                4 if closed

                else 1 if kind == "Point"

                else 2
            )

            if len(p) < minimum:

                issues.add("too_few_vertices")

                continue

            if not np.isfinite(p).all():

                issues.add("nonfinite_coordinates")

                continue

        except (ValueError, TypeError, OverflowError):

            issues.add("invalid_coordinate_structure")

            continue


        # Geographic coordinate bounds

        if geographic:

            if (

                np.any(np.abs(p[:, 0]) > 180)

                or np.any(np.abs(p[:, 1]) > 90)
            ):

                issues.add("invalid_geographic_bounds")

        else:

            if (

                np.any(np.abs(p[:, 0]) > HALF + .0001)

                or np.any(p[:, 1] < NEAR - .0001)

                or np.any(p[:, 1] > FAR + .0001)
            ):

                issues.add("outside_local_bev_grid")


        # Polygon ring validation

        if closed and not np.array_equal(p[0], p[-1]):

            issues.add("unclosed_ring")

        if closed and len(np.unique(p, axis=0)) < 3:

            issues.add("degenerate_ring")

        elif kind != "Point" and np.all(p == p[0]):

            issues.add("degenerate_line")

    return sorted(issues)


# ==================================================
# ANNOTATION AUDIT ENGINE
# ==================================================

class Audit:

    def __init__(self):

        self.sources = defaultdict(Counter)

        self.frames = defaultdict(Counter)

        self.issues = []

        self.input_issues = []

        self.layer_counts = Counter()


    def add(self, source, fid, rid, layer, issues):

        if fid not in frame_ids:

            issues = list(issues) + ["unknown_frame"]

        if not rid:

            issues = list(issues) + ["missing_record_id"]

        issues = sorted(set(issues))

        state = "flagged" if issues else "passed"

        self.sources[source]["records"] += 1

        self.sources[source][state] += 1

        self.layer_counts[(source, layer)] += 1

        if fid in frame_ids:

            self.frames[fid][source + "_records"] += 1

            self.frames[fid][source + "_flagged"] += bool(issues)

        if issues:

            self.issues.append({

                "source": source,

                "frame_id": fid or "",

                "record_id": rid or "",

                "layer": layer,

                "issue_codes": "|".join(issues)
            })

        return bool(issues)


    def count_check(self, source, expected):

        actual = self.sources[source]["records"]

        if actual != expected:

            self.input_issues.append({

                "source": source,

                "expected_records": expected,

                "actual_records": actual,

                "issue": "record_count_mismatch"
            })


# ==================================================
# CAMERA AND TRACKING AUDIT
# ==================================================

def camera_audit(audit, sizes):

    detected = BASE / "sequential_perception"

    tracked = BASE / "unique_tracking_ids"

    det_report = read_json(
        detected / "summary.json"
    )

    tr_report = read_json(
        tracked / "identity_summary.json"
    )

    require(

        det_report["step"] == 47

        and det_report["video_verified"]

        and det_report["processed_frames"] == len(frame_ids),

        "Step 47 output incomplete"
    )

    require(

        tr_report["step"] == 49

        and tr_report["video_verified"]

        and tr_report["sequence"] == DRIVE.name

        and tr_report["decoded_video_frames"] == len(frame_ids),

        "Step 49 output incomplete"
    )

    overlays = defaultdict(list)

    for source, path, tracking in (

        (
            "detections",
            detected / "object_detections.csv",
            False
        ),

        (
            "tracked_observations",
            tracked / "unique_track_observations.csv",
            True
        )
    ):

        for index, row in enumerate(read_csv(path), 1):

            fid = row.get("frame_id", "")

            rid = (

                row.get("unique_id")

                if tracking

                else row.get("object_id")
            )

            if (

                tracking

                and row.get("track_id") == ""

                and row.get("unique_id") == ""
            ):

                rid = f"unassigned_row_{index}"

            issues = check_camera(

                row,

                sizes.get(fid),

                tracking
            )

            flagged = audit.add(

                source,

                fid,

                rid,

                "camera_box",

                issues
            )

            if tracking and fid in sizes:

                overlays[fid].append(
                    (row, flagged)
                )

    audit.count_check(

        "detections",

        det_report["total_detection_instances"]
    )

    audit.count_check(

        "tracked_observations",

        tr_report["observations"]
        + tr_report["unassigned_observations"]
    )

    return overlays


# ==================================================
# GIS AND GEOJSON QUALITY AUDIT
# ==================================================

def gis_audit(audit):

    report = read_json(
        GIS / "gis_summary.json"
    )

    require(

        report["step"] == 57

        and report["sequence"] == DRIVE.name

        and report["video_verified"]

        and report["decoded_video_frames"] == len(frame_ids),

        "Step 57 output incomplete"
    )

    local = read_json(
        GIS / "gis_local_features.json"
    )

    require(

        local["sequence"] == DRIVE.name,

        "GIS sequence mismatch"
    )

    require(

        local["coordinate_system"]

        == "Per-frame sensor-local right, forward meters",

        "Local GIS coordinate system mismatch"
    )

    for item in local["records"]:

        props = item.get("properties")

        props = props if isinstance(props, dict) else {}

        layer = item.get("layer", "")

        issues = check_geometry(

            item.get("type"),

            item.get("coordinates"),

            layer,

            False
        )

        if (

            props.get("layer") != layer

            or not props.get("source_id")
        ):

            issues.append("invalid_feature_properties")

        audit.add(

            "local_gis",

            props.get("frame_id"),

            item.get("id"),

            layer,

            issues
        )

    del local

    audit.count_check(

        "local_gis",

        report["local_features"]
    )

    if report["geojson_exported"]:

        for layer in tuple(TYPES) + ("gps_positions",):

            filename = (

                "sensor_positions"

                if layer == "gps_positions"

                else layer
            )

            data = read_json(
                GIS / f"{filename}.geojson"
            )

            require(

                data.get("type") == "FeatureCollection"

                and isinstance(data.get("features"), list),

                f"Invalid GeoJSON collection: {filename}"
            )

            source = (

                "gps_positions"

                if layer == "gps_positions"

                else "geographic_gis"
            )

            for f in data["features"]:

                props = f.get("properties")

                props = props if isinstance(props, dict) else {}

                geom = f.get("geometry")

                geom = geom if isinstance(geom, dict) else {}

                issues = check_geometry(

                    geom.get("type"),

                    geom.get("coordinates"),

                    layer,

                    True
                )

                if f.get("type") != "Feature":

                    issues.append("invalid_feature_type")

                if layer != "gps_positions" and (

                    props.get("layer") != layer

                    or not props.get("source_id")
                ):

                    issues.append("invalid_feature_properties")

                audit.add(

                    source,

                    props.get("frame_id"),

                    f.get("id"),

                    layer,

                    issues
                )

        audit.count_check(

            "geographic_gis",

            report["geographic_features"]
        )

        audit.count_check(

            "gps_positions",

            report["gps_pose_frames"]
        )

    return report["geojson_exported"]


# ==================================================
# PROFESSIONAL QA DASHBOARD
# ==================================================

def dashboard(
    image,
    frame,
    n,
    stats,
    overlays,
    geo_available,
    input_issue_count
):

    canvas = np.full(

        (H, W, 3),

        BG,

        dtype=np.uint8
    )

    put(

        canvas,

        "ROADVISION AI | ANNOTATION SCHEMA QUALITY CHECKER",

        (24, 42),

        .85,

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

    for row, flagged in overlays:

        vals = [

            number(row.get(k))

            for k in ("x1", "y1", "x2", "y2")
        ]

        if any(v is None for v in vals):

            continue

        x1, y1, x2, y2 = map(int, vals)

        h, w = image.shape[:2]

        if not (

            0 <= x1 < x2 < w

            and 0 <= y1 < y2 < h
        ):

            continue

        color = RED if flagged else GREEN

        cv2.rectangle(

            image,

            (x1, y1),

            (x2, y2),

            color,

            2
        )

        put(

            image,

            row.get("short_id", ""),

            (x1, max(y1 - 5, 14)),

            .40,

            color
        )

    put(

        canvas,

        "Tracked camera annotations",

        (24, 120),

        .70,

        CYAN
    )

    canvas[145:720, 18:980] = fit(

        image,

        962,

        575
    )

    put(

        canvas,

        "Schema audit - current frame",

        (1020, 120),

        .70,

        CYAN
    )

    labels = (

        "Detection rows",

        "Tracking rows",

        "Local GIS records",

        "Geographic GIS records",

        "GPS positions"
    )

    for i, (source, label) in enumerate(zip(SOURCES, labels)):

        y = 172 + 105 * i

        total = stats.get(source + "_records", 0)

        bad = stats.get(source + "_flagged", 0)

        color = RED if bad else GREEN

        put(

            canvas,

            label,

            (1020, y),

            .64
        )

        put(

            canvas,

            f"Checked: {total}   Flagged: {bad}",

            (1020, y + 32),

            .62,

            color,

            2
        )

        cv2.rectangle(

            canvas,

            (1020, y + 46),

            (1550, y + 55),

            (55, 55, 55),

            -1
        )

        if total:

            good_width = int(
                530 * (total - bad) / total
            )

            if good_width > 0:

                cv2.rectangle(

                    canvas,

                    (1020, y + 46),

                    (1020 + good_width, y + 55),

                    GREEN,

                    -1
                )

            if bad:

                cv2.rectangle(

                    canvas,

                    (1020 + good_width, y + 46),

                    (1550, y + 55),

                    RED,

                    -1
                )

    total = sum(

        stats.get(s + "_records", 0)

        for s in SOURCES
    )

    bad = sum(

        stats.get(s + "_flagged", 0)

        for s in SOURCES
    )

    put(

        canvas,

        f"Records checked: {total} | Flagged: {bad} | "

        f"Dataset count mismatches: {input_issue_count}",

        (24, 765),

        .70,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame: {frame} | "

        f"Geographic export: {'available' if geo_available else 'unavailable'}",

        (24, 810),

        .60,

        CYAN
    )

    put(

        canvas,

        "Green: structural checks passed | Red: review required. "

        "Schema pass is not annotation accuracy.",

        (24, 868),

        .58,

        WHITE
    )

    return canvas


# ==================================================
# MAIN QUALITY CHECK PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "annotation_schema_summary.json").unlink(
        missing_ok=True
    )

    sizes = {}

    for fid in frame_ids:

        img = cv2.imread(
            str(camera_files[fid])
        )

        require(

            img is not None,

            f"Unreadable camera frame: {fid}"
        )

        h, w = img.shape[:2]

        sizes[fid] = (w, h)

    audit = Audit()

    overlays = camera_audit(
        audit,
        sizes
    )

    geo_available = gis_audit(audit)

    print(

        "Schema audit checked records:",

        sum(
            s["records"]
            for s in audit.sources.values()
        )
    )

    video = OUT / "annotation_schema_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    frame_rows = []

    try:

        require(

            writer.isOpened(),

            "Cannot create QA video"
        )

        for n, fid in enumerate(frame_ids, 1):

            stats = audit.frames[fid]

            row = {"frame_id": fid}

            for source in SOURCES:

                for key in ("records", "flagged"):

                    row[source + "_" + key] = stats.get(

                        source + "_" + key,

                        0
                    )

            row["total_records"] = sum(

                row[s + "_records"]

                for s in SOURCES
            )

            row["flagged_records"] = sum(

                row[s + "_flagged"]

                for s in SOURCES
            )

            frame_rows.append(row)

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(

                image is not None,

                f"Cannot read {fid}"
            )

            canvas = dashboard(

                image,

                fid,

                n,

                row,

                overlays[fid],

                geo_available,

                len(audit.input_issues)
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUT / "annotation_schema_dashboard.png",

                    canvas
                )

            print(

                f"[{n}/{len(frame_ids)}] {fid} | "

                f"checked: {row['total_records']} | "

                f"flagged: {row['flagged_records']}"
            )

    finally:

        writer.release()


    # ==============================================
    # VERIFY OUTPUT VIDEO
    # ==============================================

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "QA video frame mismatch"
    )

    source_rows = [

        {

            "source": s,

            "records": audit.sources[s]["records"],

            "passed": audit.sources[s]["passed"],

            "flagged": audit.sources[s]["flagged"]
        }

        for s in SOURCES
    ]


    # ==============================================
    # ANNOTATION QUALITY REPORTS
    # ==============================================

    write_csv(

        OUT / "annotation_schema_source_metrics.csv",

        source_rows,

        list(source_rows[0])
    )

    write_csv(

        OUT / "annotation_schema_frame_metrics.csv",

        frame_rows,

        list(frame_rows[0])
    )

    write_csv(

        OUT / "annotation_schema_issues.csv",

        audit.issues,

        [
            "source",
            "frame_id",
            "record_id",
            "layer",
            "issue_codes"
        ]
    )

    write_csv(

        OUT / "annotation_schema_input_issues.csv",

        audit.input_issues,

        [
            "source",
            "expected_records",
            "actual_records",
            "issue"
        ]
    )


    # ==============================================
    # FINAL SUMMARY
    # ==============================================

    records = sum(

        r["records"]

        for r in source_rows
    )

    flagged = sum(

        r["flagged"]

        for r in source_rows
    )

    summary = {

        "project": "RoadVision AI",

        "step": 58,

        "sequence": DRIVE.name,

        "processed_frames": len(frame_rows),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "checked_records": records,

        "structurally_passed_records": records - flagged,

        "flagged_records": flagged,

        "input_count_mismatches": len(audit.input_issues),

        "schema_validation_passed":

            flagged == 0 and not audit.input_issues,

        "structural_pass_fraction":

            round(
                (records - flagged) / records,
                6
            ) if records else None,

        "geojson_checked": geo_available,

        "source_metrics": source_rows,

        "scope":

            "Structural checks only; local and geographic exports "

            "are separate records, not unique objects or accuracy",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    (OUT / "annotation_schema_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(
        "\n========== STEP 58 ANNOTATION SCHEMA SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 58 EXECUTION FINISHED")


if __name__ == "__main__":

    main()