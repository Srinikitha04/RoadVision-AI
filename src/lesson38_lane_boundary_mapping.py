"""RoadVision AI - Step 54: local lane-marking and surface-edge candidates."""

import json
import math
import time
from collections import Counter

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids,
    validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    NEAR, FAR, HALF, RES, BW, BH, W, H,
    BG, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson37_road_geometry_extraction import (
    distance_m
)

from lesson33_unique_tracking_ids import read_csv


BEV = ROOT / "outputs" / "birds_eye_view"

SOURCE = ROOT / "outputs" / "road_geometry"

OUTPUT = ROOT / "outputs" / "lane_boundary_mapping"

YELLOW = (55, 215, 255)

MAGENTA = (220, 110, 240)


# Input validation

def require(ok, msg):

    if not ok:

        raise RuntimeError(msg)


def validate_inputs():

    validate_sequence()

    summary = json.loads(

        (SOURCE / "road_geometry_summary.json").read_text(

            encoding="utf-8"
        )
    )

    require(

        summary["step"] == 53

        and summary["video_verified"]

        and summary["processed_frames"] == len(frame_ids)

        and summary["sequence"] == DRIVE.name,

        "Step 53 validation failed"
    )

    rows = read_csv(

        SOURCE / "road_geometry_metrics.csv"
    )

    require(

        [r["frame_id"] for r in rows] == frame_ids,

        "Step 53 frame order mismatch"
    )

    for folder in (

        BEV / "camera_bev",

        BEV / "visibility_masks",

        BEV / "ground_support_masks",

        BEV / "above_ground_masks",

        SOURCE / "candidate_masks"
    ):

        require(

            {

                p.stem

                for p in folder.glob("*.png")

            } == set(frame_ids),

            f"Frame list mismatch: {folder}"
        )


# Load BEV and evidence masks

def load_frame(fid):

    image = cv2.imread(

        str(

            BEV / "camera_bev" / f"{fid}.png"
        )
    )

    paths = [

        BEV / "visibility_masks",

        BEV / "ground_support_masks",

        BEV / "above_ground_masks",

        SOURCE / "candidate_masks"
    ]

    masks = [

        cv2.imread(

            str(p / f"{fid}.png"),

            cv2.IMREAD_GRAYSCALE
        )

        for p in paths
    ]

    require(

        image is not None

        and image.shape == (BH, BW, 3),

        f"Bad BEV image: {fid}"
    )

    require(

        all(

            m is not None

            and m.shape == (BH, BW)

            for m in masks
        ),

        f"Bad BEV masks: {fid}"
    )

    visible, ground, above, candidate = [

        m > 0

        for m in masks
    ]

    require(

        not np.any(candidate & ~visible),

        f"Invalid candidate mask: {fid}"
    )

    return image, visible, ground, above, candidate


# Extract road paint and surface-edge evidence

def evidence_masks(

    image,

    visible,

    ground,

    above,

    candidate
):

    interior = cv2.erode(

        candidate.astype(np.uint8),

        cv2.getStructuringElement(

            cv2.MORPH_ELLIPSE,

            (5, 5)
        ),

        borderType=cv2.BORDER_CONSTANT,

        borderValue=0

    ) > 0

    hsv = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2GRAY
    )

    h, s, v = cv2.split(hsv)

    white = (

        (v >= 105)

        & (s <= 100)
    )

    yellow = (

        (h >= 15)

        & (h <= 40)

        & (s >= 75)

        & (v >= 100)
    )

    contrast = cv2.morphologyEx(

        gray,

        cv2.MORPH_TOPHAT,

        cv2.getStructuringElement(

            cv2.MORPH_ELLIPSE,

            (15, 15)
        )
    )

    paint = (

        interior

        & (white | yellow)

        & (contrast >= 12)
    )

    edge_region = (

        visible

        & (distance_m(ground) <= 0.75)

        & (distance_m(candidate) <= 0.80)
    )

    edge = above & edge_region

    return paint, edge, interior, edge_region


# Convert image coordinates to metric coordinates

def pixel_to_metric(x, y):

    return [

        round(

            (x + 0.5) * RES - HALF,

            4
        ),

        round(

            FAR - (y + 0.5) * RES,

            4
        )
    ]


# Measure line segment properties

def line_measure(line, support, region):

    x1, y1, x2, y2 = map(int, line)

    dx = x2 - x1

    dy = y2 - y1

    length = math.hypot(dx, dy)

    if length <= 0:

        return None

    samples = max(

        2,

        int(math.ceil(length)) + 1
    )

    xs = np.rint(

        np.linspace(x1, x2, samples)

    ).astype(int)

    ys = np.rint(

        np.linspace(y1, y2, samples)

    ).astype(int)

    if (

        np.any(xs < 0)

        or np.any(xs >= BW)

        or np.any(ys < 0)

        or np.any(ys >= BH)
    ):

        return None

    angle = math.degrees(

        math.atan2(

            abs(dx),

            abs(dy)
        )
    )

    evidence_fraction = float(

        support[ys, xs].mean()
    )

    region_fraction = float(

        region[ys, xs].mean()
    )

    return (

        length * RES,

        angle,

        evidence_fraction,

        region_fraction
    )


# Hough line detection

def detect_segments(

    mask,

    region,

    kind,

    fid
):

    if not mask.any():

        return []

    kernel = cv2.getStructuringElement(

        cv2.MORPH_ELLIPSE,

        (3, 3)
    )

    support = cv2.dilate(

        mask.astype(np.uint8),

        kernel

    ) > 0

    min_m = (

        0.60

        if kind == "paint"

        else 0.90
    )

    max_gap = (

        0.20

        if kind == "paint"

        else 0.40
    )

    lines = cv2.HoughLinesP(

        support.astype(np.uint8) * 255,

        1,

        np.pi / 180,

        threshold=12,

        minLineLength=math.ceil(min_m / RES),

        maxLineGap=round(max_gap / RES)
    )

    if lines is None:

        return []

    results = []

    seen = set()

    for line in lines.reshape(-1, 4):

        x1, y1, x2, y2 = map(int, line)

        ends = tuple(

            sorted((

                (x1, y1),

                (x2, y2)
            ))
        )

        if ends in seen:

            continue

        seen.add(ends)

        measured = line_measure(

            line,

            support,

            region
        )

        if measured is None:

            continue

        length, angle, ratio, coverage = measured

        if (

            length < min_m

            or ratio < 0.55

            or coverage < 0.80
        ):

            continue

        if kind == "edge":

            label = "surface_edge_candidate"

        elif angle <= 35:

            label = "longitudinal_paint_candidate"

        elif angle >= 60:

            label = "transverse_paint_candidate"

        else:

            label = "diagonal_paint_candidate"

        results.append({

            "frame_id": fid,

            "type": label,

            "start_pixel": [x1, y1],

            "end_pixel": [x2, y2],

            "start_right_forward_m":

                pixel_to_metric(x1, y1),

            "end_right_forward_m":

                pixel_to_metric(x2, y2),

            "length_m":

                round(length, 4),

            "angle_from_forward_deg":

                round(angle, 2),

            "evidence_fraction":

                round(ratio, 4),

            "region_fraction":

                round(coverage, 4)
        })

    results.sort(

        key=lambda r: (

            -r["length_m"],

            -r["evidence_fraction"]
        )
    )

    return results


# Generate mapping visualizations

def make_views(

    image,

    candidate,

    paint,

    edge,

    features
):

    clean = np.zeros_like(image)

    clean[candidate] = image[candidate]

    evidence = np.full(

        image.shape,

        BG,

        np.uint8
    )

    evidence[paint] = YELLOW

    evidence[edge] = ORANGE

    mapped = clean.copy()

    for f in features:

        kind = f["type"]

        color = (

            ORANGE

            if kind == "surface_edge_candidate"

            else CYAN

            if kind == "longitudinal_paint_candidate"

            else MAGENTA

            if kind == "transverse_paint_candidate"

            else YELLOW
        )

        cv2.line(

            mapped,

            tuple(f["start_pixel"]),

            tuple(f["end_pixel"]),

            color,

            2,

            cv2.LINE_AA
        )

    return clean, evidence, mapped


# Lane and boundary dashboard

def dashboard(

    clean,

    evidence,

    mapped,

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

        "ROADVISION AI | LANE & ROAD BOUNDARY CANDIDATES",

        (24, 42),

        0.9,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame {n}/{len(frame_ids)}",

        (1370, 42),

        0.70,

        CYAN
    )

    put(

        canvas,

        f"Longitudinal: "
        f"{stats['longitudinal_paint_candidates']} | "

        f"Transverse: "
        f"{stats['transverse_paint_candidates']} | "

        f"Diagonal: "
        f"{stats['diagonal_paint_candidates']} | "

        f"Surface edges: "
        f"{stats['surface_edge_candidates']}",

        (24, 83),

        0.65
    )

    for x, title, img in zip(

        (18, 548, 1078),

        (

            "Ground-supported camera",

            "Paint & surface-edge evidence",

            "Candidate line segments"
        ),

        (clean, evidence, mapped)
    ):

        put(

            canvas,

            title,

            (x, 119),

            0.66,

            CYAN
        )

        canvas[

            140:826,

            x:x + 504

        ] = fit(

            img,

            504,

            686
        )

    put(

        canvas,

        "Cyan: longitudinal paint | "

        "Magenta: transverse paint | "

        "Yellow: diagonal paint | "

        "Orange: surface edge",

        (24, 851),

        0.53
    )

    put(

        canvas,

        "Local geometric hypotheses - "

        "not confirmed lanes, road boundaries "

        "or driving guidance.",

        (24, 882),

        0.60,

        WHITE
    )

    return canvas


# Main execution

def main():

    started = time.perf_counter()

    validate_inputs()

    for folder in (

        "paint_masks",

        "surface_edge_masks",

        "mapping_overlays"
    ):

        (OUTPUT / folder).mkdir(

            parents=True,

            exist_ok=True
        )

    video = OUTPUT / "lane_boundary_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    metrics = []

    features = []

    try:

        require(

            writer.isOpened(),

            "Cannot create lane boundary video"
        )

        for n, fid in enumerate(frame_ids, 1):

            image, visible, ground, above, candidate = (

                load_frame(fid)
            )

            paint, edge, interior, edge_region = (

                evidence_masks(

                    image,

                    visible,

                    ground,

                    above,

                    candidate
                )
            )

            lines = (

                detect_segments(

                    paint,

                    interior,

                    "paint",

                    fid
                )

                + detect_segments(

                    edge,

                    edge_region,

                    "edge",

                    fid
                )
            )

            for i, f in enumerate(lines, 1):

                f["feature_id"] = (

                    f"{fid}_L{i:03}"
                )

            features.extend(lines)

            counts = Counter(

                f["type"] for f in lines
            )

            stats = {

                "frame_id": fid,

                "longitudinal_paint_candidates":

                    counts["longitudinal_paint_candidate"],

                "transverse_paint_candidates":

                    counts["transverse_paint_candidate"],

                "diagonal_paint_candidates":

                    counts["diagonal_paint_candidate"],

                "surface_edge_candidates":

                    counts["surface_edge_candidate"],

                "total_segments":

                    len(lines)
            }

            metrics.append(stats)

            clean, evidence, mapped = make_views(

                image,

                candidate,

                paint,

                edge,

                lines
            )

            save_png(

                OUTPUT

                / "paint_masks"

                / f"{fid}.png",

                paint.astype(np.uint8) * 255
            )

            save_png(

                OUTPUT

                / "surface_edge_masks"

                / f"{fid}.png",

                edge.astype(np.uint8) * 255
            )

            save_png(

                OUTPUT

                / "mapping_overlays"

                / f"{fid}.png",

                mapped
            )

            canvas = dashboard(

                clean,

                evidence,

                mapped,

                stats,

                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUTPUT

                    / "lane_boundary_dashboard.png",

                    canvas
                )

            print(

                f"[{n}/{len(frame_ids)}] "

                f"{fid} | "

                f"{len(lines)} candidate segments"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "Lane boundary video frame count mismatch"
    )

    write_csv(

        OUTPUT / "lane_boundary_metrics.csv",

        metrics,

        list(metrics[0])
    )

    (

        OUTPUT / "lane_boundary_vectors.json"

    ).write_text(

        json.dumps({

            "coordinate_system":

                "Per-frame sensor-local "
                "right, forward meters",

            "sequence":

                DRIVE.name,

            "scope":

                "Paint and above-ground edge candidates; "
                "not confirmed map features",

            "features":

                features

        }, indent=2),

        encoding="utf-8"
    )

    totals = dict(

        Counter(f["type"] for f in features)
    )

    summary = {

        "project": "RoadVision AI",

        "step": 54,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "candidate_segments": len(features),

        "frames_with_segments":

            sum(

                r["total_segments"] > 0

                for r in metrics
            ),

        "feature_counts": totals,

        "meters_per_pixel": RES,

        "scope":

            "Heuristic sensor-local segments; "
            "not validated lanes, curbs "
            "or road boundaries",

        "ego_motion_compensated": False,

        "processing_seconds":

            round(

                time.perf_counter() - started,

                2
            )
    }

    (

        OUTPUT / "lane_boundary_summary.json"

    ).write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(

        "\n========== STEP 54 LANE BOUNDARY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUTPUT}")

    if not features:

        print(

            "No supported line candidates found; "

            "inspect source evidence."
        )

    print("STEP 54 EXECUTION FINISHED")


if __name__ == "__main__":

    main()