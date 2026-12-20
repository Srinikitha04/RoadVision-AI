"""RoadVision AI - Step 53: local road-surface geometry candidates."""

import json
import time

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


SOURCE = ROOT / "outputs" / "birds_eye_view"

OUTPUT = ROOT / "outputs" / "road_geometry"

MIN_AREA = 0.25

ABOVE_MARGIN = 0.35

FORWARD = FAR - (
    np.arange(BH) + 0.5
) * RES

GROUND_RADIUS = np.clip(
    0.25 + 0.015 * (FORWARD - NEAR),
    0.25,
    0.65
)


# Validation

def require(ok, msg):

    if not ok:

        raise RuntimeError(msg)


def load_source():

    validate_sequence()

    report = json.loads(

        (SOURCE / "bev_summary.json").read_text(
            encoding="utf-8"
        )
    )

    require(

        report["step"] == 52

        and report["video_verified"]

        and report["processed_frames"] == len(frame_ids)

        and report["sequence"] == DRIVE.name,

        "Step 52 report mismatch"
    )

    with np.load(

        SOURCE / "bev_transforms.npz",

        allow_pickle=False

    ) as data:

        require(

            data["frame_ids"].tolist() == frame_ids,

            "BEV frame order mismatch"
        )

        require(

            np.allclose(

                [

                    float(data[k])

                    for k in (

                        "meters_per_pixel",

                        "forward_near_m",

                        "forward_far_m",

                        "lateral_half_width_m"
                    )
                ],

                [RES, NEAR, FAR, HALF]
            ),

            "BEV grid mismatch"
        )

        planes = data["plane_z_abc"].copy()

    require(

        planes.shape == (len(frame_ids), 3),

        "Plane metadata shape mismatch"
    )

    for folder in (

        "camera_bev",

        "visibility_masks",

        "ground_support_masks",

        "above_ground_masks"
    ):

        require(

            {

                p.stem

                for p in (SOURCE / folder).glob("*.png")

            } == set(frame_ids),

            f"BEV image list mismatch: {folder}"
        )

    return planes


# Load BEV frames and masks

def load_frame(fid):

    image = cv2.imread(

        str(
            SOURCE / "camera_bev" / f"{fid}.png"
        )
    )

    masks = [

        cv2.imread(

            str(
                SOURCE / folder / f"{fid}.png"
            ),

            cv2.IMREAD_GRAYSCALE

        )

        for folder in (

            "visibility_masks",

            "ground_support_masks",

            "above_ground_masks"
        )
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

    return image, *[m > 0 for m in masks]


# Ground support distance calculation

def distance_m(hits):

    if not hits.any():

        return np.full(

            hits.shape,

            np.inf,

            dtype=np.float32
        )

    return cv2.distanceTransform(

        (~hits).astype(np.uint8),

        cv2.DIST_L2,

        cv2.DIST_MASK_PRECISE

    ) * RES


# Extract geometry candidate regions

def extract_candidates(

    visible,

    ground,

    above,

    plane_valid
):

    exclusion = (

        visible

        & (distance_m(above) <= ABOVE_MARGIN)
    )

    near_ground = (

        distance_m(ground)

        <= GROUND_RADIUS[:, None]
    )

    raw = (

        visible

        & near_ground

        & ~exclusion
    )

    if not plane_valid:

        raw[:] = False

    count, labels, stats, _ = (

        cv2.connectedComponentsWithStats(

            raw.astype(np.uint8),

            connectivity=8
        )
    )

    accepted = np.zeros(

        count,

        dtype=bool
    )

    accepted[1:] = (

        stats[1:, cv2.CC_STAT_AREA]

        * RES ** 2

        >= MIN_AREA
    )

    return accepted[labels], exclusion


# Convert pixel coordinates to local meters

def local_ring(contour):

    pts = contour.reshape(-1, 2)

    if len(pts) < 3:

        return []

    coords = [

        [

            round(

                (float(x) + 0.5) * RES - HALF,

                4
            ),

            round(

                FAR - (float(y) + 0.5) * RES,

                4
            )
        ]

        for x, y in pts
    ]

    if len({

        tuple(p) for p in coords

    }) < 3:

        return []

    return coords + [coords[0]]


# Extract vector geometry

def vectorize(candidate, fid):

    contours, hierarchy = cv2.findContours(

        candidate.astype(np.uint8) * 255,

        cv2.RETR_CCOMP,

        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:

        return [], []

    hierarchy = hierarchy[0]

    features = []

    draw = []

    for i, c in enumerate(contours):

        if (

            hierarchy[i, 3] != -1

            or cv2.contourArea(c) <= 0
        ):

            continue

        outer = cv2.approxPolyDP(

            c,

            0.10 / RES,

            True
        )

        if (

            len(outer) < 3

            or cv2.contourArea(outer) <= 0
        ):

            outer = c

        ring = local_ring(outer)

        if not ring:

            continue

        holes = []

        outlines = [outer]

        area = cv2.contourArea(outer)

        expected_holes = 0

        child = hierarchy[i, 2]

        while child != -1:

            expected_holes += 1

            h = contours[child]

            hole = local_ring(h)

            if hole and cv2.contourArea(h) > 0:

                holes.append(hole)

                outlines.append(h)

                area -= cv2.contourArea(h)

            child = hierarchy[child, 0]

        features.append({

            "geometry_id":

                f"{fid}_G{len(features) + 1:03}",

            "frame_id": fid,

            "type":

                "local_ground_surface_candidate",

            "outer_ring_right_forward_m": ring,

            "hole_rings_right_forward_m": holes,

            "contour_area_m2":

                round(
                    max(0, area) * RES ** 2,
                    4
                ),

            "hole_contours_detected":

                expected_holes,

            "hole_rings_exported":

                len(holes)
        })

        draw.append(outlines)

    return features, draw


# Create visualization images

def make_views(

    image,

    visible,

    ground,

    above,

    candidate,

    exclusion,

    outlines
):

    masked = np.zeros_like(image)

    masked[candidate] = image[candidate]

    evidence = np.full(

        image.shape,

        BG,

        np.uint8
    )

    evidence[visible] = (49, 40, 32)

    evidence[candidate] = (65, 94, 48)

    evidence[exclusion] = (45, 85, 145)

    evidence[ground & visible] = GREEN

    evidence[above & visible] = ORANGE

    geometry = masked.copy()

    for rings in outlines:

        cv2.polylines(

            geometry,

            [rings[0]],

            True,

            CYAN,

            2,

            cv2.LINE_AA
        )

        for hole in rings[1:]:

            cv2.polylines(

                geometry,

                [hole],

                True,

                ORANGE,

                1,

                cv2.LINE_AA
            )

    return masked, evidence, geometry


# Road geometry dashboard

def dashboard(

    masked,

    evidence,

    geometry,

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

        "ROADVISION AI | ROAD GEOMETRY CANDIDATES",

        (24, 42),

        0.95,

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

        f"Status: {stats['geometry_status']} | "

        f"Candidate area: "
        f"{stats['candidate_area_m2']:.2f} m2 | "

        f"Contours: {stats['geometry_count']} | "

        f"Visible area: "
        f"{stats['visible_area_m2']:.2f} m2",

        (24, 83),

        0.65
    )

    for x, title, img in zip(

        (18, 548, 1078),

        (

            "Ground-supported camera BEV",

            "LiDAR evidence & candidate mask",

            "Local contour geometry"
        ),

        (masked, evidence, geometry)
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

        "Green: ground hits | "
        "Orange: above-plane hits/exclusion | "
        "Cyan: contour | "
        "Dark: unknown or excluded",

        (24, 851),

        0.53
    )

    put(

        canvas,

        "Ground-surface hypotheses only - "

        "not confirmed road boundaries, lanes "

        "or drivable space.",

        (24, 882),

        0.60,

        WHITE
    )

    return canvas


# Main execution

def main():

    started = time.perf_counter()

    planes = load_source()

    for folder in (

        "candidate_masks",

        "ground_supported_camera",

        "geometry_overlays"
    ):

        (OUTPUT / folder).mkdir(

            parents=True,

            exist_ok=True
        )

    video = OUTPUT / "road_geometry_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    metrics = []

    all_features = []

    try:

        require(

            writer.isOpened(),

            "Cannot create road geometry video"
        )

        for n, fid in enumerate(frame_ids, 1):

            image, visible, ground, above = (

                load_frame(fid)
            )

            plane_valid = bool(

                np.isfinite(planes[n - 1]).all()
            )

            candidate, exclusion = extract_candidates(

                visible,

                ground,

                above,

                plane_valid
            )

            features, outlines = vectorize(

                candidate,

                fid
            )

            all_features.extend(features)

            status = (

                "unavailable_plane"

                if not plane_valid

                else "candidate_geometry"

                if features

                else "no_candidate_geometry"
            )

            stats = {

                "frame_id": fid,

                "geometry_status": status,

                "visible_area_m2":

                    round(

                        np.count_nonzero(visible)

                        * RES ** 2,

                        4
                    ),

                "candidate_area_m2":

                    round(

                        np.count_nonzero(candidate)

                        * RES ** 2,

                        4
                    ),

                "excluded_area_m2":

                    round(

                        np.count_nonzero(exclusion)

                        * RES ** 2,

                        4
                    ),

                "geometry_count": len(features)
            }

            metrics.append(stats)

            masked, evidence, geometry = make_views(

                image,

                visible,

                ground,

                above,

                candidate,

                exclusion,

                outlines
            )

            save_png(

                OUTPUT

                / "candidate_masks"

                / f"{fid}.png",

                candidate.astype(np.uint8) * 255
            )

            save_png(

                OUTPUT

                / "ground_supported_camera"

                / f"{fid}.png",

                masked
            )

            save_png(

                OUTPUT

                / "geometry_overlays"

                / f"{fid}.png",

                geometry
            )

            canvas = dashboard(

                masked,

                evidence,

                geometry,

                stats,

                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUTPUT

                    / "road_geometry_dashboard.png",

                    canvas
                )

            print(

                f"[{n}/{len(frame_ids)}] "

                f"{fid} | {status} | "

                f"area "

                f"{stats['candidate_area_m2']:.2f} m2 | "

                f"{len(features)} contours"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "Road geometry video frame count mismatch"
    )

    write_csv(

        OUTPUT / "road_geometry_metrics.csv",

        metrics,

        list(metrics[0])
    )

    (

        OUTPUT / "road_geometry_vectors.json"

    ).write_text(

        json.dumps({

            "coordinate_system":

                "Per-frame sensor-local "
                "right, forward meters",

            "sequence":

                DRIVE.name,

            "scope":

                "Unvalidated ground-surface contour "
                "candidates; not GIS-ready polygons",

            "features":

                all_features

        }, indent=2),

        encoding="utf-8"
    )

    frames_with_geometry = sum(

        r["geometry_count"] > 0

        for r in metrics
    )

    summary = {

        "project": "RoadVision AI",

        "step": 53,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "frames_with_geometry":

            frames_with_geometry,

        "frames_without_geometry":

            len(metrics) - frames_with_geometry,

        "geometry_candidates":

            len(all_features),

        "meters_per_pixel": RES,

        "minimum_candidate_component_area_m2":

            MIN_AREA,

        "above_ground_exclusion_margin_m":

            ABOVE_MARGIN,

        "ground_support_radius_m":

            [0.25, 0.65],

        "scope":

            "Sensor-local ground-surface hypotheses; "

            "no semantic road validation "

            "or ego compensation",

        "processing_seconds":

            round(

                time.perf_counter() - started,

                2
            )
    }

    (

        OUTPUT / "road_geometry_summary.json"

    ).write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(

        "\n========== STEP 53 ROAD GEOMETRY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUTPUT}")

    require(

        frames_with_geometry > 0,

        "No usable geometry candidates; "

        "inspect Step 52 ground masks"
    )

    print("STEP 53 EXECUTION FINISHED")


if __name__ == "__main__":

    main()