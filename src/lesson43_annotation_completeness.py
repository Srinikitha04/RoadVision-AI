"""RoadVision AI - Step 59: missing and duplicate annotation record audit."""

import hashlib
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    W, H, BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson41_gis_mapping import load_layers, LAYERS

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require, number
)


BASE = ROOT / "outputs"

OUT = BASE / "annotation_completeness"

GIS = BASE / "gis_mapping"

EXPECTED_FRAMES = set(frame_ids)

RED = (65, 75, 245)


TRACK_FIELDS = (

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
)


# ==================================================
# ANNOTATION AUDIT ENGINE
# ==================================================

class Audit:

    def __init__(self):

        self.issues = []

        self.frame_counts = defaultdict(Counter)

        self.totals = Counter()


    def flag(
        self,
        fid,
        source,
        code,
        record_id,
        count=1,
        severity="error",
        detail=""
    ):

        self.issues.append({

            "frame_id": fid,

            "source": source,

            "issue_code": code,

            "record_id": record_id,

            "occurrences": count,

            "severity": severity,

            "detail": detail
        })

        self.frame_counts[fid][code] += count

        self.frame_counts[fid][severity] += count

        self.totals[code] += count

        self.totals[severity] += count


    def compare(self, expected, actual, source):

        for key, count in (expected - actual).items():

            fid, layer, rid = key

            self.flag(

                fid,

                source,

                "missing_record",

                rid,

                count,

                detail=layer
            )

        for key, count in (actual - expected).items():

            fid, layer, rid = key

            self.flag(

                fid,

                source,

                "unexpected_record",

                rid,

                count,

                detail=layer
            )


    def duplicate_keys(self, counts, source):

        for (fid, layer, rid), count in counts.items():

            if count > 1:

                self.flag(

                    fid,

                    source,

                    "duplicate_id",

                    rid,

                    count - 1,

                    detail=layer
                )


# ==================================================
# EXPECTED FRAME AND RECORD COUNT VALIDATION
# ==================================================

def manifest_counts(
    rows,
    actual,
    columns,
    source,
    audit
):

    by_frame = defaultdict(list)

    for row in rows:

        by_frame[row["frame_id"]].append(row)

    for fid in frame_ids:

        entries = by_frame.get(fid, [])

        if not entries:

            audit.flag(

                fid,

                source,

                "missing_frame_metadata",

                fid
            )

            continue

        if len(entries) > 1:

            audit.flag(

                fid,

                source,

                "duplicate_frame_metadata",

                fid,

                len(entries) - 1
            )

        expected = sum(

            int(entries[0][key])

            for key in columns
        )

        diff = expected - actual[fid]

        if diff:

            audit.flag(

                fid,

                source,

                "frame_count_shortfall"
                if diff > 0
                else "frame_count_excess",

                fid,

                abs(diff),

                detail=f"expected={expected}; actual={actual[fid]}"
            )

    for fid in by_frame.keys() - EXPECTED_FRAMES:

        audit.flag(

            fid,

            source,

            "unexpected_frame_metadata",

            fid
        )


# ==================================================
# DUPLICATE CAMERA ANNOTATION DETECTION
# ==================================================

def audit_camera_rows(
    rows,
    source,
    id_field,
    audit
):

    counts = Counter()

    ids = Counter()

    boxes = {}

    review_rows = set()

    for index, row in enumerate(rows):

        fid = row["frame_id"]

        counts[fid] += 1

        rid = row.get(id_field, "")

        if fid not in EXPECTED_FRAMES:

            audit.flag(

                fid,

                source,

                "unexpected_annotation_frame",

                rid
            )

        if rid:

            ids[(fid, "camera_box", rid)] += 1

        signature = (

            fid,

            row["class"],

            row["x1"],

            row["y1"],

            row["x2"],

            row["y2"]
        )

        if signature in boxes:

            old_index, old_id = boxes[signature]

            audit.flag(

                fid,

                source,

                "exact_duplicate_box",

                rid or str(index),

                severity="review",

                detail=f"matches {old_id}"
            )

            review_rows.update(
                (old_index, index)
            )

        else:

            boxes[signature] = (

                index,

                rid or str(index)
            )

    audit.duplicate_keys(
        ids,
        source
    )

    return counts, review_rows


# ==================================================
# TRACKING RECORD FINGERPRINTS
# ==================================================

def track_keys(rows):

    result = Counter()

    for row in rows:

        signature = json.dumps(

            [row[k] for k in TRACK_FIELDS],

            separators=(",", ":")
        )

        digest = hashlib.sha256(

            signature.encode()

        ).hexdigest()[:24]

        result[(

            row["frame_id"],

            "tracking_row",

            f"{row['track_id']}:{digest}"

        )] += 1

    return result


# ==================================================
# TRACK REGISTRY CONSISTENCY
# ==================================================

def audit_registry(rows, registry, audit):

    observations = Counter(

        row["unique_id"]

        for row in rows

        if row["unique_id"]
    )

    registered = Counter(

        row["unique_id"]

        for row in registry
    )

    for row in registry:

        uid = row["unique_id"]

        fid = row["first_frame"]

        declared = int(row["observations"])

        if registered[uid] > 1:

            continue

        if observations[uid] != declared:

            audit.flag(

                fid,

                "track_registry",

                "registry_count_mismatch",

                uid,

                abs(observations[uid] - declared),

                detail=(
                    f"declared={declared}; "
                    f"actual={observations[uid]}"
                )
            )

    first = {}

    for row in rows:

        if row["unique_id"]:

            first.setdefault(

                row["unique_id"],

                row["frame_id"]
            )

    for uid in observations.keys() - registered.keys():

        audit.flag(

            first[uid],

            "track_registry",

            "missing_registry_id",

            uid
        )

    for uid, count in registered.items():

        if count > 1:

            fid = next(

                row["first_frame"]

                for row in registry

                if row["unique_id"] == uid
            )

            audit.flag(

                fid,

                "track_registry",

                "duplicate_id",

                uid,

                count - 1
            )


# ==================================================
# CAMERA AND TRACKING COMPLETENESS AUDIT
# ==================================================

def camera_audit(audit):

    detect = BASE / "sequential_perception"

    tracking = BASE / "bytetrack_tracking"

    identity = BASE / "unique_tracking_ids"

    detections = read_csv(
        detect / "object_detections.csv"
    )

    raw_tracks = read_csv(
        tracking / "tracked_objects.csv"
    )

    tracks = read_csv(
        identity / "unique_track_observations.csv"
    )

    det_counts, _ = audit_camera_rows(

        detections,

        "detections",

        "object_id",

        audit
    )

    track_counts, review = audit_camera_rows(

        tracks,

        "tracked_observations",

        "unique_id",

        audit
    )

    manifest_counts(

        read_csv(detect / "frame_metrics.csv"),

        det_counts,

        ("objects",),

        "detection_manifest",

        audit
    )

    manifest_counts(

        read_csv(tracking / "tracking_frames.csv"),

        track_counts,

        (
            "active_tracks",
            "untracked_returned"
        ),

        "tracking_manifest",

        audit
    )

    audit.compare(

        track_keys(raw_tracks),

        track_keys(tracks),

        "tracking_export"
    )

    audit_registry(

        tracks,

        read_csv(identity / "track_registry.csv"),

        audit
    )

    overlays = defaultdict(list)

    identity_counts = Counter(

        (r["frame_id"], r["unique_id"])

        for r in tracks

        if r["unique_id"]
    )

    for index, row in enumerate(tracks):

        duplicate = bool(row["unique_id"]) and identity_counts[

            (
                row["frame_id"],
                row["unique_id"]
            )

        ] > 1

        overlays[row["frame_id"]].append(

            (
                row,
                index in review or duplicate
            )
        )

    return det_counts, track_counts, overlays


# ==================================================
# GIS GEOMETRY FINGERPRINT
# ==================================================

def geom_fingerprint(item):

    coords = item["coordinates"]

    if item["type"] == "LineString":

        forward = tuple(

            tuple(p)

            for p in coords
        )

        backward = forward[::-1]

        coords = min(
            forward,
            backward
        )

    data = json.dumps(

        [
            item["type"],
            coords
        ],

        separators=(",", ":")
    )

    return hashlib.sha256(
        data.encode()
    ).digest()


# ==================================================
# GIS COMPLETENESS AND DUPLICATE CHECKER
# ==================================================

def gis_audit(audit):

    report = read_json(
        GIS / "gis_summary.json"
    )

    require(

        report["step"] == 57

        and report["video_verified"]

        and report["sequence"] == DRIVE.name,

        "Step 57 input incomplete"
    )

    # Rebuild expected GIS features

    by_frame = load_layers()

    expected = Counter(

        (
            fid,
            item["layer"],
            item["id"]
        )

        for fid, items in by_frame.items()

        for item in items
    )

    del by_frame

    local = read_json(
        GIS / "gis_local_features.json"
    )

    actual = Counter()

    seen = {}

    local_counts = Counter()

    for item in local["records"]:

        fid = item["properties"]["frame_id"]

        layer = item["layer"]

        rid = item["id"]

        actual[(fid, layer, rid)] += 1

        local_counts[fid] += 1

        fp = (

            fid,

            layer,

            item["properties"].get("type"),

            geom_fingerprint(item)
        )

        if fp in seen:

            audit.flag(

                fid,

                "local_gis",

                "exact_duplicate_geometry",

                rid,

                severity="review",

                detail=f"matches {seen[fp]}"
            )

        else:

            seen[fp] = rid

    del local, seen

    audit.compare(

        expected,

        actual,

        "local_gis_export"
    )

    audit.duplicate_keys(

        actual,

        "local_gis_export"
    )

    del actual

    geo_counts = Counter()

    gps_counts = Counter()

    if report["geojson_exported"]:

        meta = read_csv(
            GIS / "gis_frame_metrics.csv"
        )

        require(

            [r["frame_id"] for r in meta] == frame_ids,

            "GIS metadata frame order mismatch"
        )

        pose_frames = {

            r["frame_id"]

            for r in meta

            if r["pose_available"].lower() == "true"
        }

        geo_frames = {

            r["frame_id"]

            for r in meta

            if r["pose_available"].lower() == "true"

            and r["ground_plane_available"].lower() == "true"
        }

        expected_geo = Counter({

            k: v

            for k, v in expected.items()

            if k[0] in geo_frames
        })

        actual_geo = Counter()

        for layer in LAYERS:

            data = read_json(
                GIS / f"{layer}.geojson"
            )

            for f in data["features"]:

                fid = f["properties"]["frame_id"]

                actual_geo[(

                    fid,

                    layer,

                    f["id"]

                )] += 1

                geo_counts[fid] += 1

        audit.compare(

            expected_geo,

            actual_geo,

            "geographic_gis_export"
        )

        audit.duplicate_keys(

            actual_geo,

            "geographic_gis_export"
        )

        data = read_json(
            GIS / "sensor_positions.geojson"
        )

        actual_gps = Counter()

        for f in data["features"]:

            fid = f["properties"]["frame_id"]

            actual_gps[(

                fid,

                "gps",

                f["id"]

            )] += 1

            gps_counts[fid] += 1

        expected_gps = Counter({

            (fid, "gps", fid): 1

            for fid in pose_frames
        })

        audit.compare(

            expected_gps,

            actual_gps,

            "gps_export"
        )

        audit.duplicate_keys(

            actual_gps,

            "gps_export"
        )

    return (

        local_counts,

        geo_counts,

        gps_counts,

        report["geojson_exported"]
    )


# ==================================================
# QUALITY CHECK DASHBOARD
# ==================================================

def dashboard(image, overlays, stats, n):

    canvas = np.full(

        (H, W, 3),

        BG,

        np.uint8
    )

    put(

        canvas,

        "ROADVISION AI | MISSING & DUPLICATE ANNOTATION CHECKER",

        (24, 42),

        .82,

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

    for row, flagged in overlays:

        vals = [

            number(row.get(k))

            for k in ("x1", "y1", "x2", "y2")
        ]

        if any(v is None for v in vals):

            continue

        x1, y1, x2, y2 = map(int, vals)

        h, w = image.shape[:2]

        if (

            0 <= x1 < x2 < w

            and 0 <= y1 < y2 < h
        ):

            color = ORANGE if flagged else GREEN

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

                .4,

                color
            )

    put(

        canvas,

        "Tracking observation review",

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

        "Current frame audit",

        (1020, 120),

        .70,

        CYAN
    )

    fields = (

        (
            "Detection / tracking rows",
            f"{stats['detection_rows']} / {stats['tracking_rows']}",
            WHITE
        ),

        (
            "Local / geographic GIS",
            f"{stats['local_gis_rows']} / {stats['geographic_gis_rows']}",
            WHITE
        ),

        (
            "Missing record occurrences",
            str(stats["missing_records"]),
            RED if stats["missing_records"] else GREEN
        ),

        (
            "Duplicate ID occurrences",
            str(stats["duplicate_ids"]),
            RED if stats["duplicate_ids"] else GREEN
        ),

        (
            "Exact duplicate box / GIS reviews",
            str(stats["duplicate_reviews"]),
            ORANGE if stats["duplicate_reviews"] else GREEN
        ),

        (
            "Other integrity flags",
            str(stats["other_integrity_flags"]),
            RED if stats["other_integrity_flags"] else GREEN
        )
    )

    for i, (label, value, color) in enumerate(fields):

        y = 164 + 91 * i

        put(

            canvas,

            label,

            (1020, y),

            .61
        )

        put(

            canvas,

            value,

            (1020, y + 32),

            .75,

            color,

            2
        )

    put(

        canvas,

        f"Integrity flag occurrences: {stats['integrity_flags']} | "

        f"Review flag occurrences: {stats['duplicate_reviews']}",

        (24, 765),

        .70,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame ID: {stats['frame_id']}",

        (24, 812),

        .60,

        CYAN
    )

    put(

        canvas,

        "Missing exported records are not missed objects. "

        "Duplicate geometry needs review; repeated frames are allowed.",

        (24, 868),

        .49,

        WHITE
    )

    return canvas


# ==================================================
# MAIN ANNOTATION QUALITY PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    validate_sequence()

    report = read_json(

        BASE

        / "annotation_schema_validation"

        / "annotation_schema_summary.json"
    )

    require(

        report["step"] == 58

        and report["sequence"] == DRIVE.name

        and report["video_verified"]

        and report["processed_frames"] == len(frame_ids),

        "Step 58 input incomplete"
    )

    OUT.mkdir(

        parents=True,

        exist_ok=True
    )

    (OUT / "annotation_completeness_summary.json").unlink(

        missing_ok=True
    )

    audit = Audit()

    det, tracks, overlays = camera_audit(audit)

    local, geo, gps, geo_available = gis_audit(audit)

    print(f"Audit events: {len(audit.issues)}")

    video = OUT / "annotation_completeness_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    metrics = []

    try:

        require(

            writer.isOpened(),

            "Cannot create completeness video"
        )

        for n, fid in enumerate(frame_ids, 1):

            c = audit.frame_counts[fid]

            row = {

                "frame_id": fid,

                "detection_rows": det[fid],

                "tracking_rows": tracks[fid],

                "local_gis_rows": local[fid],

                "geographic_gis_rows": geo[fid],

                "gps_rows": gps[fid],

                "missing_records": c["missing_record"],

                "duplicate_ids": c["duplicate_id"],

                "duplicate_reviews": c["review"],

                "integrity_flags": c["error"],

                "other_integrity_flags":

                    c["error"]

                    - c["missing_record"]

                    - c["duplicate_id"]
            }

            metrics.append(row)

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(

                image is not None,

                f"Cannot read frame {fid}"
            )

            canvas = dashboard(

                image,

                overlays[fid],

                row,

                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUT / "annotation_completeness_dashboard.png",

                    canvas
                )

            print(

                f"[{n}/{len(frame_ids)}] {fid} | "

                f"integrity: {c['error']} | "

                f"review: {c['review']}"
            )

    finally:

        writer.release()


    # ==============================================
    # VIDEO VERIFICATION
    # ==============================================

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "QA video frame count mismatch"
    )


    # ==============================================
    # CSV REPORT EXPORT
    # ==============================================

    write_csv(

        OUT / "annotation_completeness_frame_metrics.csv",

        metrics,

        list(metrics[0])
    )

    write_csv(

        OUT / "annotation_completeness_issues.csv",

        audit.issues,

        [
            "frame_id",
            "source",
            "issue_code",
            "record_id",
            "occurrences",
            "severity",
            "detail"
        ]
    )


    # ==============================================
    # FINAL QUALITY SUMMARY
    # ==============================================

    summary = {

        "project": "RoadVision AI",

        "step": 59,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "detection_rows": sum(det.values()),

        "tracking_rows": sum(tracks.values()),

        "local_gis_rows": sum(local.values()),

        "geographic_gis_rows": sum(geo.values()),

        "gps_rows": sum(gps.values()),

        "geojson_checked": geo_available,

        "integrity_flag_occurrences": audit.totals["error"],

        "review_flag_occurrences": audit.totals["review"],

        "issue_events": len(audit.issues),

        "issue_counts": {

            k: v

            for k, v in audit.totals.items()

            if k not in ("error", "review")
        },

        "frames_with_flags": sum(

            bool(audit.frame_counts[f])

            for f in frame_ids

            if audit.frame_counts[f]["error"]

            or audit.frame_counts[f]["review"]
        ),

        "record_integrity_passed":

            audit.totals["error"] == 0,

        "scope":

            "Export consistency and exact duplicate candidates; "

            "not ground-truth annotation completeness",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    (OUT / "annotation_completeness_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(

        "\n========== STEP 59 ANNOTATION COMPLETENESS SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 59 EXECUTION FINISHED")


if __name__ == "__main__":

    main()