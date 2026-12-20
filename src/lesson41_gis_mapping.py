"""RoadVision AI - Step 57: GIS visualization and geographic export."""

import json
import time
from collections import Counter, defaultdict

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


BASE = ROOT / "outputs"
OUT = BASE / "gis_mapping"

LAYERS = (
    "surface_outlines",
    "lane_boundary_lines",
    "road_segments",
    "centerlines",
    "road_markings"
)

COLORS = {

    "surface_outlines": (100, 100, 100),

    "lane_boundary_lines": CYAN,

    "road_segments": GREEN,

    "centerlines": (55, 220, 255),

    "road_markings": ORANGE
}


SOURCES = [

    (53, "road_geometry",
     "road_geometry", "geometry_candidates"),

    (54, "lane_boundary_mapping",
     "lane_boundary", "candidate_segments"),

    (55, "road_segment_centerlines",
     "road_segment", "segment_candidates"),

    (56, "road_marking_mapping",
     "road_marking", None)
]


# ==================================================
# VALIDATION AND JSON UTILITIES
# ==================================================

def require(ok, message):

    if not ok:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, value):

    path.write_text(
        json.dumps(value, allow_nan=False),
        encoding="utf-8"
    )


# ==================================================
# INTEGRATE PREVIOUS GIS FEATURES
# ==================================================

def load_layers():

    validate_sequence()

    by_frame = {
        fid: []
        for fid in frame_ids
    }

    for step, folder, prefix, count_key in SOURCES:

        path = BASE / folder

        report = read_json(
            path / f"{prefix}_summary.json"
        )

        require(
            report["step"] == step
            and report["sequence"] == DRIVE.name
            and report["video_verified"]
            and report["processed_frames"] == len(frame_ids)
            and report["decoded_video_frames"] == len(frame_ids)
            and np.isclose(report["meters_per_pixel"], RES),
            f"Step {step} verification failed"
        )

        data = read_json(
            path / f"{prefix}_vectors.json"
        )

        require(
            data["sequence"] == DRIVE.name
            and data["coordinate_system"]
            == "Per-frame sensor-local right, forward meters",
            f"Step {step} coordinate mismatch"
        )

        source = data["features"]

        expected = report[count_key] if count_key else sum(
            report[k]
            for k in (
                "crosswalk_candidates",
                "stop_line_candidates",
                "yield_line_candidates"
            )
        )

        require(
            len(source) == expected,
            f"Step {step} count mismatch"
        )

        for f in source:

            fid = f["frame_id"]

            require(
                fid in by_frame,
                f"Unexpected frame: {fid}"
            )

            sid = (
                f.get("feature_id")
                or f.get("geometry_id")
                or f.get("segment_id")
            )

            require(
                bool(sid),
                f"Missing feature ID in Step {step}"
            )

            props = {
                k: v
                for k, v in f.items()
                if isinstance(v, (str, int, float, bool))
            }

            props["source_step"] = step
            props["source_id"] = sid

            def add(layer, kind, coords):

                by_frame[fid].append({

                    "id": f"{layer}_{sid}",

                    "layer": layer,

                    "properties": dict(
                        props,
                        layer=layer
                    ),

                    "type": kind,

                    "coordinates": coords
                })

            if step == 53:

                add(
                    "surface_outlines",
                    "MultiLineString",
                    [f["outer_ring_right_forward_m"]]
                    + f["hole_rings_right_forward_m"]
                )

            elif step == 54:

                add(
                    "lane_boundary_lines",
                    "LineString",
                    [
                        f["start_right_forward_m"],
                        f["end_right_forward_m"]
                    ]
                )

            elif step == 55:

                add(
                    "road_segments",
                    "Polygon",
                    [f["outer_ring_right_forward_m"]]
                )

                add(
                    "centerlines",
                    "LineString",
                    f["centerline_right_forward_m"]
                )

            else:

                add(
                    "road_markings",
                    "MultiLineString",
                    f["outer_rings_right_forward_m"]
                )

    return by_frame


# ==================================================
# GPS / IMU POSE LOADING
# ==================================================

def read_poses():

    calib = DRIVE.parent / "calib_imu_to_velo.txt"

    if not calib.is_file():

        return (
            {},
            None,
            None,
            "IMU-to-LiDAR calibration missing"
        )

    try:

        values = dict(
            line.split(":", 1)
            for line in calib.read_text().splitlines()
            if ":" in line
        )

        r = np.array(
            values["R"].split(),
            dtype=float
        ).reshape(3, 3)

        t = np.array(
            values["T"].split(),
            dtype=float
        ).reshape(3)

        require(
            np.isfinite(r).all()
            and np.isfinite(t).all()
            and np.allclose(
                r.T @ r,
                np.eye(3),
                atol=1e-4
            )
            and np.isclose(
                np.linalg.det(r),
                1,
                atol=1e-4
            ),
            "Invalid IMU calibration"
        )

    except (OSError, ValueError, KeyError, RuntimeError) as exc:

        return {}, None, None, str(exc)

    poses = {}

    for fid in frame_ids:

        path = DRIVE / "oxts" / "data" / f"{fid}.txt"

        if not path.is_file():
            continue

        try:

            p = np.array(
                path.read_text().split(),
                dtype=float
            )

            if (
                p.size == 30
                and np.isfinite(p[:6]).all()
                and -89 < p[0] < 89
                and -180 < p[1] < 180
                and not (p[0] == 0 and p[1] == 0)
            ):

                poses[fid] = p

        except (OSError, ValueError):

            continue

    status = (
        "OXTS pose available"
        if poses
        else "No usable OXTS poses"
    )

    return poses, r, t, status


# ==================================================
# 3D ROTATION MATRICES
# ==================================================

def rotation(roll, pitch, yaw):

    cr, sr = np.cos(roll), np.sin(roll)

    cp, sp = np.cos(pitch), np.sin(pitch)

    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([

        [1, 0, 0],

        [0, cr, -sr],

        [0, sr, cr]
    ])

    ry = np.array([

        [cp, 0, sp],

        [0, 1, 0],

        [-sp, 0, cp]
    ])

    rz = np.array([

        [cy, -sy, 0],

        [sy, cy, 0],

        [0, 0, 1]
    ])

    return rz @ ry @ rx


# ==================================================
# LOCAL TO GEOGRAPHIC COORDINATES
# ==================================================

def to_lonlat(points, plane, pose, r, t):

    xy = np.asarray(points, dtype=float)

    a, b, c = plane

    x = xy[:, 1]

    y = -xy[:, 0]

    z = a * x + b * y + c

    xyz = np.column_stack((x, y, z))

    # LiDAR to IMU coordinate transformation

    imu = (xyz - t) @ r

    # IMU to east/north/up rotation

    enu = imu @ rotation(*pose[3:6]).T

    lat, lon = pose[:2]

    phi = np.deg2rad(lat)

    # WGS84 local tangent approximation

    semimajor = 6378137.0

    e2 = 6.69437999014e-3

    denom = 1 - e2 * np.sin(phi) ** 2

    n = semimajor / np.sqrt(denom)

    m = (
        semimajor * (1 - e2)
        / denom ** 1.5
    )

    result = np.column_stack((

        lon + np.rad2deg(
            enu[:, 0] / (n * np.cos(phi))
        ),

        lat + np.rad2deg(
            enu[:, 1] / m
        )
    ))

    require(
        np.isfinite(result).all(),
        "Invalid geographic coordinates"
    )

    return np.round(result, 8).tolist()


# ==================================================
# GEOJSON FEATURE GENERATION
# ==================================================

def geographic_feature(item, project):

    kind = item["type"]

    coords = item["coordinates"]

    if kind == "LineString":

        geo = project(coords)

    else:

        geo = [
            project(line)
            for line in coords
        ]

        # Correct polygon ring orientation

        if kind == "Polygon":

            for i, ring in enumerate(geo):

                ring[-1] = ring[0][:]

                p = np.array(ring)

                p -= p[0].copy()

                area2 = float(
                    np.sum(
                        p[:-1, 0] * p[1:, 1]
                        - p[1:, 0] * p[:-1, 1]
                    )
                )

                require(
                    area2 != 0,
                    "Degenerate projected polygon"
                )

                if (
                    (i == 0 and area2 < 0)
                    or (i > 0 and area2 > 0)
                ):

                    geo[i] = ring[::-1]

    return {

        "type": "Feature",

        "id": item["id"],

        "properties": dict(

            item["properties"],

            georef_method="KITTI OXTS approximate WGS84"
        ),

        "geometry": {

            "type": kind,

            "coordinates": geo
        }
    }


# ==================================================
# LOCAL GIS VISUALIZATION
# ==================================================

def local_pixels(points):

    p = np.asarray(points, dtype=float)

    return np.rint(

        np.column_stack((

            (p[:, 0] + HALF) / RES - .5,

            (FAR - p[:, 1]) / RES - .5
        ))

    ).astype(np.int32)


def draw_item(image, item, project):

    lines = (

        [item["coordinates"]]

        if item["type"] == "LineString"

        else item["coordinates"]
    )

    color = COLORS[item["layer"]]

    for line in lines:

        if len(line) >= 2:

            cv2.polylines(

                image,

                [project(line)],

                False,

                color,

                2 if item["layer"] in (
                    "centerlines",
                    "road_markings"
                ) else 1,

                cv2.LINE_AA
            )


def local_views(items):

    base = np.full(
        (BH, BW, 3),
        BG,
        np.uint8
    )

    for d in range(5, 40, 5):

        y = int((FAR - d) / RES)

        cv2.line(
            base,
            (0, y),
            (BW - 1, y),
            (55, 55, 55),
            1
        )

        put(
            base,
            f"{d}m",
            (5, y - 4),
            .42
        )

    surfaces = base.copy()

    markings = base.copy()

    for item in items:

        layer = item["layer"]

        if layer in (
            "surface_outlines",
            "road_segments",
            "centerlines"
        ):

            draw_item(
                surfaces,
                item,
                local_pixels
            )

        if layer in (
            "surface_outlines",
            "lane_boundary_lines",
            "road_markings"
        ):

            draw_item(
                markings,
                item,
                local_pixels
            )

    return surfaces, markings


# ==================================================
# GLOBAL GIS MAP PREVIEW
# ==================================================

def global_view(poses, fid, geo_items):

    view = np.full(
        (BH, BW, 3),
        BG,
        np.uint8
    )

    if not poses:

        put(
            view,
            "GPS/IMU unavailable",
            (20, 100),
            .65,
            ORANGE
        )

        put(
            view,
            "Local geometry saved",
            (20, 140),
            .60
        )

        return view

    path = np.array([

        [p[1], p[0]]

        for p in poses.values()
    ])

    origin = path[0]

    scale = np.array([

        np.cos(np.deg2rad(origin[1])),

        1.0

    ]) * 111320

    xy = (path - origin) * scale

    center = (
        xy.min(axis=0)
        + xy.max(axis=0)
    ) / 2

    extent = np.ptp(xy, axis=0) + 120

    px_per_m = min(

        (BW - 30) / extent[0],

        (BH - 30) / extent[1]
    )

    def project(points):

        p = (

            (np.asarray(points) - origin)
            * scale
            - center

        ) * px_per_m

        return np.rint(

            np.column_stack((

                p[:, 0] + BW / 2,

                BH / 2 - p[:, 1]
            ))

        ).astype(np.int32)

    last = None

    for frame in frame_ids:

        if frame not in poses:

            last = None

            continue

        p = poses[frame]

        point = tuple(
            project([[p[1], p[0]]])[0]
        )

        if last is not None:

            cv2.line(
                view,
                last,
                point,
                WHITE,
                2,
                cv2.LINE_AA
            )

        last = point

    for f in geo_items:

        draw_item(

            view,

            dict(
                f["geometry"],
                layer=f["properties"]["layer"]
            ),

            project
        )

    if fid in poses:

        p = poses[fid]

        loc = tuple(
            project([[p[1], p[0]]])[0]
        )

        cv2.circle(
            view,
            loc,
            5,
            ORANGE,
            -1
        )

    put(
        view,
        "GPS path / current frame",
        (14, 32),
        .53
    )

    put(
        view,
        "Approximate geographic placement",
        (14, 58),
        .45
    )

    return view


# ==================================================
# PROFESSIONAL GIS DASHBOARD
# ==================================================

def dashboard(
    surfaces,
    markings,
    world,
    counts,
    n,
    available
):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | GIS LAYER VISUALIZATION",
        (24, 42),
        .9,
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

        f"Surface outlines: {counts['surface_outlines']} | "
        f"Boundary lines: {counts['lane_boundary_lines']} | "
        f"Segments: {counts['road_segments']} | "
        f"Markings: {counts['road_markings']}"
        f" | GPS: {'available' if available else 'unavailable'}",

        (24, 83),

        .58
    )

    for x, label, im in zip(

        (18, 548, 1078),

        (
            "Surface & centerline layers",
            "Boundary & marking layers",
            "Geographic preview"
        ),

        (
            surfaces,
            markings,
            world
        )
    ):

        put(
            canvas,
            label,
            (x, 119),
            .66,
            CYAN
        )

        canvas[140:826, x:x + 504] = fit(
            im,
            504,
            686
        )

    put(
        canvas,
        "Grey: contours | Green: surface strips | "
        "Yellow: centerlines | Cyan: line evidence | "
        "Orange: marking evidence",
        (24, 851),
        .52
    )

    put(
        canvas,
        "Research candidates; repeated frame observations, "
        "not a validated HD map.",
        (24, 882),
        .60
    )

    return canvas


# ==================================================
# MAIN SEQUENTIAL GIS PROCESSING
# ==================================================

def main():

    started = time.perf_counter()

    by_frame = load_layers()

    poses, r, t, pose_status = read_poses()

    with np.load(

        BASE / "birds_eye_view" / "bev_transforms.npz",

        allow_pickle=False

    ) as data:

        require(

            data["frame_ids"].tolist() == frame_ids,

            "BEV frame mismatch"
        )

        planes = data["plane_z_abc"].copy()

    require(

        planes.shape == (len(frame_ids), 3),

        "Invalid plane metadata"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "gis_summary.json").unlink(
        missing_ok=True
    )

    for layer in LAYERS + ("sensor_positions",):

        (OUT / f"{layer}.geojson").unlink(
            missing_ok=True
        )

    all_local = []

    global_layers = defaultdict(list)

    metrics = []

    video = OUT / "gis_mapping_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create GIS video"
        )

        for i, fid in enumerate(frame_ids):

            items = by_frame[fid]

            all_local.extend(items)

            counts = Counter(

                item["layer"]

                for item in items
            )

            geo_items = []

            pose_valid = (

                fid in poses

                and np.isfinite(planes[i]).all()
            )

            if pose_valid:

                for item in items:

                    f = geographic_feature(

                        item,

                        lambda pts: to_lonlat(

                            pts,

                            planes[i],

                            poses[fid],

                            r,

                            t
                        )
                    )

                    geo_items.append(f)

                    global_layers[item["layer"]].append(f)

            stats = {

                "frame_id": fid,

                **{
                    k: counts[k]
                    for k in LAYERS
                },

                "local_features":
                    len(items),

                "geographic_features":
                    len(geo_items),

                "pose_available":
                    fid in poses,

                "ground_plane_available":
                    bool(np.isfinite(planes[i]).all())
            }

            metrics.append(stats)

            surfaces, markings = local_views(
                items
            )

            world = global_view(

                poses,

                fid,

                geo_items
            )

            canvas = dashboard(

                surfaces,

                markings,

                world,

                counts,

                i + 1,

                fid in poses
            )

            writer.write(canvas)

            if i == 0:

                save_png(

                    OUT / "gis_dashboard.png",

                    canvas
                )

            print(

                f"[{i+1}/{len(frame_ids)}] {fid} | "

                f"local: {len(items)} | "

                f"geo: {len(geo_items)}"
            )

    finally:

        writer.release()


    # ==============================================
    # VERIFY OUTPUT VIDEO
    # ==============================================

    decoded = verify_video(video)

    require(

        decoded == len(frame_ids),

        "GIS video frame count mismatch"
    )


    # ==============================================
    # LOCAL GIS FEATURE EXPORT
    # ==============================================

    save_json(

        OUT / "gis_local_features.json",

        {

            "sequence": DRIVE.name,

            "coordinate_system":
                "Per-frame sensor-local right, forward meters",

            "scope":
                "Local feature records; not RFC 7946 GeoJSON",

            "records":
                all_local
        }
    )


    # ==============================================
    # CSV EXPORT
    # ==============================================

    write_csv(

        OUT / "gis_frame_metrics.csv",

        metrics,

        list(metrics[0])
    )


    # ==============================================
    # WGS84 GEOJSON EXPORT
    # ==============================================

    if poses:

        for layer in LAYERS:

            save_json(

                OUT / f"{layer}.geojson",

                {

                    "type": "FeatureCollection",

                    "features": global_layers[layer]
                }
            )

        gps = [

            {

                "type": "Feature",

                "id": fid,

                "properties": {

                    "frame_id": fid,

                    "sequence": DRIVE.name
                },

                "geometry": {

                    "type": "Point",

                    "coordinates": [

                        float(poses[fid][1]),

                        float(poses[fid][0])
                    ]
                }
            }

            for fid in frame_ids

            if fid in poses
        ]

        save_json(

            OUT / "sensor_positions.geojson",

            {

                "type": "FeatureCollection",

                "features": gps
            }
        )


    # ==============================================
    # GIS PROCESSING SUMMARY
    # ==============================================

    summary = {

        "project": "RoadVision AI",

        "step": 57,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "local_features": len(all_local),

        "local_layer_counts": dict(

            Counter(

                item["layer"]

                for item in all_local
            )
        ),

        "gps_pose_frames": len(poses),

        "frames_with_geographic_features": sum(

            m["geographic_features"] > 0

            for m in metrics
        ),

        "geographic_features": sum(

            len(v)

            for v in global_layers.values()
        ),

        "geojson_exported": bool(poses),

        "pose_status": pose_status,

        "meters_per_pixel": RES,

        "scope":

            "Approximate pose-based placement; "

            "no deduplication, SLAM or driving validation",

        "processing_seconds": round(

            time.perf_counter() - started,

            2
        )
    }

    save_json(

        OUT / "gis_summary.json",

        summary
    )

    print(
        "\n========== STEP 57 GIS SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 57 EXECUTION FINISHED")


if __name__ == "__main__":

    main()