"""RoadVision AI - Step 55: local surface segments and centerlines."""

import json
import time

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids,
    validate_sequence, write_csv
)

from lesson36_birds_eye_view_transformation import (
    FAR, HALF, RES, BW, BH, W, H,
    BG, WHITE, CYAN, GREEN,
    put, fit, save_png, verify_video
)


ROAD = ROOT / "outputs" / "road_geometry"
LANES = ROOT / "outputs" / "lane_boundary_mapping"
OUT = ROOT / "outputs" / "road_segment_centerlines"

MIN_WIDTH_M = 1.5
MIN_SPAN_M = 1.0
MAX_SHIFT_M = 0.25

MIN_WIDTH_PX = int(np.ceil(MIN_WIDTH_M / RES))

YELLOW = (55, 220, 255)


# ==================================================
# VALIDATION
# ==================================================

def require(ok, message):

    if not ok:
        raise RuntimeError(message)


def validate_inputs():

    validate_sequence()

    for folder, filename, step in (
        (ROAD, "road_geometry_summary.json", 53),
        (LANES, "lane_boundary_summary.json", 54)
    ):

        report = json.loads(
            (folder / filename).read_text(
                encoding="utf-8"
            )
        )

        require(
            report["step"] == step
            and report["sequence"] == DRIVE.name
            and report["video_verified"]
            and report["processed_frames"] == len(frame_ids)
            and report["decoded_video_frames"] == len(frame_ids)
            and np.isclose(report["meters_per_pixel"], RES),
            f"Step {step} output verification failed"
        )

    for folder in (
        ROAD / "candidate_masks",
        ROAD / "ground_supported_camera",
        LANES / "mapping_overlays"
    ):

        require(
            {p.stem for p in folder.glob("*.png")}
            == set(frame_ids),
            f"Frame list mismatch: {folder}"
        )


# ==================================================
# ROAD SURFACE SEGMENT EXTRACTION
# ==================================================

def extract_tracks(mask):

    edges = np.diff(
        np.pad(mask, ((0, 0), (1, 1))),
        axis=1
    )

    tracks = []
    active = []

    for r in range(BH - 1, -1, -1):

        ends = np.flatnonzero(edges[r])

        runs = [
            (r, int(a), int(b - 1))
            for a, b in zip(ends[::2], ends[1::2])
            if b - a >= MIN_WIDTH_PX
        ]

        links = []

        for _, a, b in runs:

            links.append([
                i
                for i, t in enumerate(active)
                if min(b, t[-1][2])
                >= max(a, t[-1][1])
            ])

        use_count = [0] * len(active)

        for ids in links:
            for i in ids:
                use_count[i] += 1

        next_active = []

        for run, ids in zip(runs, links):

            _, a, b = run
            chosen = None

            if len(ids) == 1 and use_count[ids[0]] == 1:

                old = active[ids[0]]

                _, c, d = old[-1]

                overlap = min(b, d) - max(a, c) + 1

                width = min(
                    b - a + 1,
                    d - c + 1
                )

                shift = (
                    abs((a + b) - (c + d))
                    * RES / 2
                )

                if (
                    overlap >= 0.5 * width
                    and shift <= MAX_SHIFT_M
                ):
                    chosen = old

            if chosen is None:

                chosen = []
                tracks.append(chosen)

            chosen.append(run)
            next_active.append(chosen)

        active = next_active

    return [
        t for t in tracks
        if (t[0][0] - t[-1][0]) * RES
        >= MIN_SPAN_M - 1e-9
    ]


# ==================================================
# PIXEL TO METRIC COORDINATE CONVERSION
# ==================================================

def metric_edge(x, y):

    return [
        round(x * RES - HALF, 4),
        round(FAR - y * RES, 4)
    ]


# ==================================================
# CENTERLINE AND SEGMENT GEOMETRY
# ==================================================

def describe_track(track, fid, index):

    rows = np.array(track, dtype=np.int32)

    r, a, b = rows.T

    mid = (a + b) / 2.0

    widths = (b - a + 1) * RES

    center = [
        metric_edge(x + 0.5, y + 0.5)
        for x, y in zip(mid, r)
    ]

    length = np.linalg.norm(
        np.diff(np.array(center), axis=0),
        axis=1
    ).sum()

    left = []
    right = []

    for y, x1, x2 in track:

        left.extend([
            metric_edge(x1, y + 1),
            metric_edge(x1, y)
        ])

        right.extend([
            metric_edge(x2 + 1, y + 1),
            metric_edge(x2 + 1, y)
        ])

    ring = []

    for p in left + right[::-1]:

        if not ring or p != ring[-1]:
            ring.append(p)

    ring.append(ring[0])

    return {

        "segment_id": f"{fid}_S{index:03d}",

        "frame_id": fid,

        "type": "local_surface_segment_candidate",

        "centerline_right_forward_m": center,

        "outer_ring_right_forward_m": ring,

        "centerline_length_m":
            round(float(length), 4),

        "forward_span_m":
            round(float((r[0] - r[-1]) * RES), 4),

        "median_support_width_m":
            round(float(np.median(widths)), 4),

        "min_support_width_m":
            round(float(widths.min()), 4),

        "max_support_width_m":
            round(float(widths.max()), 4),

        "support_area_m2":
            round(float(widths.sum() * RES), 4),

        "touches_grid_edge": bool(
            np.any(
                (a == 0)
                | (b == BW - 1)
                | (r == 0)
                | (r == BH - 1)
            )
        )
    }


# ==================================================
# VISUALIZATION
# ==================================================

def make_views(clean, candidate, tracks):

    selected = np.zeros(
        (BH, BW),
        dtype=np.uint8
    )

    for track in tracks:

        for r, a, b in track:

            selected[r, a:b + 1] = 255

    require(
        not np.any((selected > 0) & ~candidate),
        "Segment extends outside candidate surface"
    )

    support = np.full_like(clean, BG)

    support[candidate] = (55, 65, 65)

    support[selected > 0] = (70, 140, 65)

    overlay = clean.copy()

    overlay[selected > 0] = (
        0.55 * clean[selected > 0]
        + 0.45 * np.array([50, 180, 60])
    ).astype(np.uint8)

    for track in tracks:

        r, a, b = np.array(
            track,
            dtype=np.int32
        ).T

        mid = np.rint(
            (a + b) / 2.0
        ).astype(np.int32)

        for view in (support, overlay):

            cv2.polylines(
                view,
                [np.column_stack((a, r))],
                False,
                CYAN,
                1,
                cv2.LINE_AA
            )

            cv2.polylines(
                view,
                [np.column_stack((b, r))],
                False,
                CYAN,
                1,
                cv2.LINE_AA
            )

            cv2.polylines(
                view,
                [np.column_stack((mid, r))],
                False,
                YELLOW,
                2,
                cv2.LINE_AA
            )

    return selected, support, overlay


# ==================================================
# DASHBOARD
# ==================================================

def dashboard(previous, support, overlay, stats, n):

    canvas = np.full(
        (H, W, 3),
        BG,
        dtype=np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | ROAD SEGMENT & CENTERLINE CANDIDATES",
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

    put(
        canvas,
        f"Segments: {stats['segment_count']} | "
        f"Total centerline length: "
        f"{stats['total_centerline_length_m']:.2f} m | "
        f"Selected surface: {stats['selected_area_m2']:.2f} m2",
        (24, 83),
        .65
    )

    for x, title, image in zip(

        (18, 548, 1078),

        (
            "Step 54 boundary evidence",
            "Surface segment candidates",
            "Local centerline overlay"
        ),

        (previous, support, overlay)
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
        "Green: selected surface | Cyan: support extent | "
        "Yellow: midpoint centerline",
        (24, 851),
        .55
    )

    put(
        canvas,
        "Sensor-local hypotheses only - "
        "not confirmed road topology or driving guidance.",
        (24, 882),
        .60,
        WHITE
    )

    return canvas


# ==================================================
# MAIN SEQUENTIAL PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    validate_inputs()

    for folder in (
        "segment_masks",
        "centerline_overlays"
    ):

        (OUT / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    (OUT / "road_segment_summary.json").unlink(
        missing_ok=True
    )

    video = OUT / "road_segment_centerline_video.mp4"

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
            "Cannot create output video"
        )

        for n, fid in enumerate(frame_ids, 1):

            name = f"{fid}.png"

            mask = cv2.imread(
                str(ROAD / "candidate_masks" / name),
                cv2.IMREAD_GRAYSCALE
            )

            clean = cv2.imread(
                str(ROAD / "ground_supported_camera" / name)
            )

            previous = cv2.imread(
                str(LANES / "mapping_overlays" / name)
            )

            require(
                mask is not None
                and mask.shape == (BH, BW),
                f"Invalid candidate mask: {fid}"
            )

            require(
                all(
                    im is not None
                    and im.shape == (BH, BW, 3)
                    for im in (clean, previous)
                ),
                f"Invalid images: {fid}"
            )

            candidate = mask > 0

            tracks = extract_tracks(candidate)

            segments = [
                describe_track(t, fid, i)
                for i, t in enumerate(tracks, 1)
            ]

            features.extend(segments)

            selected, support, overlay = make_views(
                clean,
                candidate,
                tracks
            )

            area = (
                float(np.count_nonzero(selected))
                * RES ** 2
            )

            require(
                np.isclose(
                    area,
                    sum(
                        f["support_area_m2"]
                        for f in segments
                    )
                ),
                f"Support area mismatch: {fid}"
            )

            stats = {

                "frame_id": fid,

                "segment_count": len(segments),

                "total_centerline_length_m": round(
                    sum(
                        f["centerline_length_m"]
                        for f in segments
                    ),
                    4
                ),

                "selected_area_m2":
                    round(area, 4),

                "candidate_area_m2": round(
                    float(candidate.sum()) * RES ** 2,
                    4
                )
            }

            metrics.append(stats)

            save_png(
                OUT / "segment_masks" / name,
                selected
            )

            save_png(
                OUT / "centerline_overlays" / name,
                overlay
            )

            canvas = dashboard(
                previous,
                support,
                overlay,
                stats,
                n
            )

            writer.write(canvas)

            if n == 1:

                save_png(
                    OUT / "road_segment_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] "
                f"{fid} | {len(segments)} segments"
            )

    finally:

        writer.release()


    # ==============================================
    # VIDEO VERIFICATION
    # ==============================================

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Output video frame count mismatch"
    )


    # ==============================================
    # CSV EXPORT
    # ==============================================

    write_csv(
        OUT / "road_segment_metrics.csv",
        metrics,
        list(metrics[0])
    )


    # ==============================================
    # VECTOR GEOMETRY EXPORT
    # ==============================================

    (OUT / "road_segment_vectors.json").write_text(

        json.dumps({

            "coordinate_system":
                "Per-frame sensor-local right, forward meters",

            "sequence": DRIVE.name,

            "scope":
                "Ground-support strips and midpoint "
                "centerlines; not semantic roads",

            "features": features

        }),

        encoding="utf-8"
    )


    # ==============================================
    # EXECUTION SUMMARY
    # ==============================================

    summary = {

        "project": "RoadVision AI",

        "step": 55,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "frames_with_segments": sum(
            m["segment_count"] > 0
            for m in metrics
        ),

        "frames_without_segments": sum(
            m["segment_count"] == 0
            for m in metrics
        ),

        "segment_candidates": len(features),

        "meters_per_pixel": RES,

        "minimum_support_width_m": MIN_WIDTH_M,

        "minimum_forward_span_m": MIN_SPAN_M,

        "ego_motion_compensated": False,

        "scope":
            "Sensor-local surface hypotheses; "
            "not verified roads or lane widths",

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    (OUT / "road_segment_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(
        "\n========== STEP 55 ROAD SEGMENT SUMMARY =========="
    )

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"Outputs saved: {OUT}")

    print("STEP 55 EXECUTION FINISHED")


if __name__ == "__main__":

    main()