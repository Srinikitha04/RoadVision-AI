"""RoadVision AI - Step 56: road-marking pattern candidates."""

import json
import time
from collections import Counter

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids,
    validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    FAR, HALF, RES, BW, BH, W, H,
    BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)


ROAD = ROOT / "outputs" / "road_geometry"
LANES = ROOT / "outputs" / "lane_boundary_mapping"
SEGMENTS = ROOT / "outputs" / "road_segment_centerlines"
OUT = ROOT / "outputs" / "road_marking_mapping"


CROSSWALK = "crosswalk_pattern_candidate"
STOP = "stop_line_like_candidate"
YIELD = "yield_triangle_pattern_candidate"

COLORS = {
    CROSSWALK: GREEN,
    STOP: CYAN,
    YIELD: ORANGE
}


# ==================================================
# INPUT VALIDATION
# ==================================================

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_inputs():

    validate_sequence()

    for folder, filename, step in (
        (ROAD, "road_geometry_summary.json", 53),
        (LANES, "lane_boundary_summary.json", 54),
        (SEGMENTS, "road_segment_summary.json", 55)
    ):

        s = json.loads(
            (folder / filename).read_text(
                encoding="utf-8"
            )
        )

        require(
            s["step"] == step
            and s["sequence"] == DRIVE.name
            and s["video_verified"]
            and s["processed_frames"] == len(frame_ids)
            and s["decoded_video_frames"] == len(frame_ids)
            and np.isclose(s["meters_per_pixel"], RES),
            f"Step {step} verification failed"
        )

    for folder in (
        ROAD / "candidate_masks",
        ROAD / "ground_supported_camera",
        LANES / "paint_masks",
        SEGMENTS / "centerline_overlays"
    ):

        require(
            {p.stem for p in folder.glob("*.png")}
            == set(frame_ids),
            f"Frame list mismatch: {folder}"
        )


# ==================================================
# FRAME LOADING
# ==================================================

def load_frame(fid):

    name = f"{fid}.png"

    clean = cv2.imread(
        str(ROAD / "ground_supported_camera" / name)
    )

    previous = cv2.imread(
        str(SEGMENTS / "centerline_overlays" / name)
    )

    masks = [
        cv2.imread(
            str(path / name),
            cv2.IMREAD_GRAYSCALE
        )
        for path in (
            ROAD / "candidate_masks",
            LANES / "paint_masks"
        )
    ]

    require(
        all(
            im is not None
            and im.shape == (BH, BW, 3)
            for im in (clean, previous)
        ),
        f"Invalid image: {fid}"
    )

    require(
        all(
            m is not None
            and m.shape == (BH, BW)
            for m in masks
        ),
        f"Invalid mask: {fid}"
    )

    candidate, paint = [m > 0 for m in masks]

    return clean, previous, candidate, paint & candidate


# ==================================================
# METRIC COORDINATE TRANSFORMATION
# ==================================================

def metric_point(x, y):

    return [
        round((float(x) + .5) * RES - HALF, 4),
        round(FAR - (float(y) + .5) * RES, 4)
    ]


# ==================================================
# ROAD MARKING SHAPE EXTRACTION
# ==================================================

def shape_candidates(paint, candidate):

    closed = cv2.morphologyEx(
        paint.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )
    ).astype(bool) & candidate

    contours, _ = cv2.findContours(
        closed.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    bars = []
    triangles = []

    for i, contour in enumerate(contours):

        area = cv2.contourArea(contour) * RES ** 2

        if area < .045 or area > 6:
            continue

        rect = cv2.minAreaRect(contour)

        box = cv2.boxPoints(rect).astype(float)

        edges = np.roll(box, -1, axis=0) - box

        lengths = np.linalg.norm(edges, axis=1)

        j = int(np.argmax(lengths))

        length = float(lengths[j] * RES)

        width = float(lengths.min() * RES)

        if width < .10 or length < .20:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        local = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        shifted = contour - np.array(
            [[[x, y]]],
            dtype=np.int32
        )

        cv2.drawContours(
            local,
            [shifted],
            -1,
            1,
            cv2.FILLED
        )

        raw_fraction = float(
            paint[y:y+h, x:x+w][local > 0].mean()
        )

        if raw_fraction < .45:
            continue

        center = np.array(rect[0], dtype=float)

        axis = edges[j] / lengths[j]

        outline = cv2.approxPolyDP(
            contour,
            .75,
            True
        ).reshape(-1, 2)

        if len(outline) < 3:
            continue

        feature = dict(
            id=i,
            c=center,
            u=axis,
            length=length,
            width=width,
            outline=outline,
            raw_fraction=raw_fraction
        )

        fill = area / (length * width)

        # Elongated marking candidates

        if (
            .8 <= length <= 6
            and .10 <= width <= .80
            and length / width >= 2.5
            and fill >= .45
        ):

            bars.append(feature)

        # Triangle-like marking candidates

        approx = cv2.approxPolyDP(
            contour,
            .045 * cv2.arcLength(contour, True),
            True
        )

        if (
            len(approx) == 3
            and cv2.isContourConvex(approx)
            and .045 <= area <= .85
            and .22 <= length <= 1.40
            and width >= .15
            and length / width <= 2.8
        ):

            tri_area = (
                cv2.contourArea(approx)
                * RES ** 2
            )

            if (
                tri_area > 0
                and .70 <= area / tri_area <= 1.30
            ):

                triangles.append(
                    dict(
                        feature,
                        tri=approx.reshape(3, 2).astype(float)
                    )
                )

    return bars, triangles


# ==================================================
# REGULAR MARKING PATTERN GROUPING
# ==================================================

def regular_group(
    items,
    along,
    min_gap,
    max_gap,
    anchor_id,
    gap_ok=None
):

    ordered = sorted(
        items,
        key=lambda q: float(q["c"] @ along)
    )

    groups = []
    run = []
    gaps = []

    for q in ordered:

        if run:

            gap = float(
                (q["c"] - run[-1]["c"]) @ along
            ) * RES

            valid = min_gap <= gap <= max_gap

            if gap_ok is not None:

                valid = valid and gap_ok(
                    run[-1],
                    q,
                    gap
                )

            if gaps:

                valid = (
                    valid
                    and max(gaps + [gap])
                    <= 1.8 * min(gaps + [gap])
                )

            if not valid:

                groups.append(run)

                run = []
                gaps = []

            else:

                gaps.append(gap)

        run.append(q)

    if run:
        groups.append(run)

    return next(
        (
            g for g in groups
            if len(g) >= 3
            and any(q["id"] == anchor_id for q in g)
        ),
        []
    )


# ==================================================
# CROSSWALK PATTERN DETECTION
# ==================================================

def crosswalk_groups(bars):

    used = set()
    groups = []

    for a in sorted(
        bars,
        key=lambda q: -q["length"]
    ):

        if a["id"] in used:
            continue

        u = a["u"]

        v = np.array([-u[1], u[0]])

        nearby = []

        for b in bars:

            if b["id"] in used:
                continue

            delta = (b["c"] - a["c"]) * RES

            if (
                abs(b["u"] @ u)
                >= np.cos(np.deg2rad(12))
                and .60 <= b["length"] / a["length"] <= 1.65
                and .45 <= b["width"] / a["width"] <= 2.20
                and abs(delta @ u) <= .40 * a["length"]
            ):

                nearby.append(b)

        g = regular_group(
            nearby,
            v,
            .28,
            1.50,
            a["id"],
            lambda p, q, gap:
                gap >= .5 * (p["width"] + q["width"]) + .05
        )

        if g:

            groups.append(g)

            used.update(q["id"] for q in g)

    return groups, used


# ==================================================
# TRIANGLE TIP ORIENTATION
# ==================================================

def tip_sign(triangle, normal):

    z = np.sort(
        triangle["tri"] @ normal * RES
    )

    low = float(z[1] - z[0])
    high = float(z[2] - z[1])

    if high >= .15 and low <= .45 * high:
        return 1

    if low >= .15 and high <= .45 * low:
        return -1

    return 0


# ==================================================
# YIELD LINE PATTERN DETECTION
# ==================================================

def yield_groups(triangles, excluded):

    used = set(excluded)

    groups = []

    for a in triangles:

        if a["id"] in used:
            continue

        best = []

        for b in triangles:

            if (
                b["id"] == a["id"]
                or b["id"] in used
            ):
                continue

            delta = b["c"] - a["c"]

            d = float(np.linalg.norm(delta))

            if not .25 <= d * RES <= 1.50:
                continue

            u = delta / d

            v = np.array([-u[1], u[0]])

            sign = tip_sign(a, v)

            if sign == 0:
                continue

            compatible = [

                q for q in triangles

                if q["id"] not in used

                and abs(
                    (q["c"] - a["c"]) @ v
                ) * RES <= .18

                and .60 <= q["length"] / a["length"] <= 1.65

                and .60 <= q["width"] / a["width"] <= 1.65

                and tip_sign(q, v) == sign
            ]

            g = regular_group(
                compatible,
                u,
                .25,
                1.50,
                a["id"]
            )

            if len(g) > len(best):

                best = g

        if best:

            groups.append(best)

            used.update(q["id"] for q in best)

    return groups, used


# ==================================================
# INTEGRATED ROAD MARKING DETECTION
# ==================================================

def detect_markings(paint, candidate, fid):

    bars, triangles = shape_candidates(
        paint,
        candidate
    )

    crossings, used = crosswalk_groups(bars)

    yields, used = yield_groups(
        triangles,
        used
    )

    results = [
        (CROSSWALK, g)
        for g in crossings
    ]

    results += [
        (YIELD, g)
        for g in yields
    ]

    # Stop-line-like marking candidates

    for a in bars:

        angle = np.degrees(
            np.arctan2(
                abs(a["u"][0]),
                abs(a["u"][1])
            )
        )

        if (
            a["id"] not in used
            and a["length"] >= 2.0
            and a["width"] <= .65
            and angle >= 60
        ):

            results.append((STOP, [a]))

    features = []

    for index, (kind, group) in enumerate(results, 1):

        rings = []
        centers = []

        for q in group:

            ring = [
                metric_point(x, y)
                for x, y in q["outline"]
            ]

            rings.append(ring + [ring[0]])

            centers.append(
                metric_point(*q["c"])
            )

        features.append({

            "feature_id": f"{fid}_M{index:03d}",

            "frame_id": fid,

            "type": kind,

            "component_count": len(group),

            "outer_rings_right_forward_m": rings,

            "component_centers_right_forward_m": centers,

            "mean_paint_fraction": round(
                float(
                    np.mean([
                        q["raw_fraction"]
                        for q in group
                    ])
                ),
                4
            )
        })

    return results, features


# ==================================================
# ROAD MARKING VISUALIZATION
# ==================================================

def make_views(clean, paint, results):

    evidence = np.full_like(clean, BG)

    evidence[paint] = (55, 215, 255)

    overlay = clean.copy()

    marked = np.zeros(
        (BH, BW),
        dtype=np.uint8
    )

    for kind, group in results:

        color = COLORS[kind]

        for q in group:

            polygon = q["outline"].astype(
                np.int32
            )

            cv2.polylines(
                overlay,
                [polygon],
                True,
                color,
                2,
                cv2.LINE_AA
            )

            cv2.fillPoly(
                marked,
                [polygon],
                255
            )

    return evidence, overlay, marked


# ==================================================
# PROFESSIONAL DASHBOARD
# ==================================================

def dashboard(previous, evidence, overlay, stats, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | CROSSWALK, STOP & YIELD MARKING CANDIDATES",
        (24, 42),
        .80,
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

    put(
        canvas,
        f"Crosswalk patterns: {stats['crosswalk_candidates']} | "
        f"Stop-line-like: {stats['stop_line_candidates']} | "
        f"Yield patterns: {stats['yield_line_candidates']}",
        (24, 83),
        .65
    )

    for x, title, image in zip(

        (18, 548, 1078),

        (
            "Step 55 surface context",
            "Paint evidence",
            "Marking pattern candidates"
        ),

        (
            previous,
            evidence,
            overlay
        )
    ):

        put(
            canvas,
            title,
            (x, 119),
            .66,
            CYAN
        )

        canvas[140:826, x:x + 504] = fit(
            image,
            504,
            686
        )

    put(
        canvas,
        "Green: crosswalk pattern | Cyan: stop-line-like | "
        "Orange: yield triangles",
        (24, 851),
        .55
    )

    put(
        canvas,
        "Unvalidated appearance-based patterns. "
        "No traffic-rule or road-priority inference.",
        (24, 882),
        .60,
        WHITE
    )

    return canvas


# ==================================================
# MAIN PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    validate_inputs()

    for folder in (
        "marking_overlays",
        "marking_masks"
    ):

        (OUT / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    (OUT / "road_marking_summary.json").unlink(
        missing_ok=True
    )

    video = OUT / "road_marking_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    features = []

    metrics = []

    try:

        require(
            writer.isOpened(),
            "Cannot create video"
        )

        for n, fid in enumerate(frame_ids, 1):

            clean, previous, candidate, paint = load_frame(
                fid
            )

            results, items = detect_markings(
                paint,
                candidate,
                fid
            )

            features.extend(items)

            counts = Counter(
                f["type"] for f in items
            )

            stats = {

                "frame_id": fid,

                "crosswalk_candidates":
                    counts[CROSSWALK],

                "stop_line_candidates":
                    counts[STOP],

                "yield_line_candidates":
                    counts[YIELD],

                "total_candidates":
                    len(items)
            }

            metrics.append(stats)

            evidence, overlay, marked = make_views(
                clean,
                paint,
                results
            )

            marked[~candidate] = 0

            save_png(
                OUT / "marking_overlays" / f"{fid}.png",
                overlay
            )

            save_png(
                OUT / "marking_masks" / f"{fid}.png",
                marked
            )

            canvas = dashboard(
                previous,
                evidence,
                overlay,
                stats,
                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(
                    OUT / "road_marking_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] "
                f"{fid} | {len(items)} candidates"
            )

    finally:

        writer.release()


    # ==============================================
    # VERIFY OUTPUT VIDEO
    # ==============================================

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Video frame count mismatch"
    )


    # ==============================================
    # CSV EXPORT
    # ==============================================

    write_csv(
        OUT / "road_marking_metrics.csv",
        metrics,
        list(metrics[0])
    )


    # ==============================================
    # VECTOR EXPORT
    # ==============================================

    (OUT / "road_marking_vectors.json").write_text(

        json.dumps({

            "coordinate_system":
                "Per-frame sensor-local right, forward meters",

            "sequence": DRIVE.name,

            "scope":
                "Appearance-based marking patterns, "
                "not confirmed traffic controls",

            "features": features

        }),

        encoding="utf-8"
    )


    # ==============================================
    # FINAL SUMMARY
    # ==============================================

    summary = {

        "project": "RoadVision AI",

        "step": 56,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "frames_with_candidates": sum(
            m["total_candidates"] > 0
            for m in metrics
        ),

        "frames_without_candidates": sum(
            m["total_candidates"] == 0
            for m in metrics
        ),

        "crosswalk_candidates": sum(
            m["crosswalk_candidates"]
            for m in metrics
        ),

        "stop_line_candidates": sum(
            m["stop_line_candidates"]
            for m in metrics
        ),

        "yield_line_candidates": sum(
            m["yield_line_candidates"]
            for m in metrics
        ),

        "meters_per_pixel": RES,

        "ego_motion_compensated": False,

        "scope":
            "Heuristic patterns; no semantic validation "
            "or traffic control inference",

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "road_marking_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(
        "\n========== STEP 56 ROAD MARKING SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 56 EXECUTION FINISHED")


if __name__ == "__main__":

    main()