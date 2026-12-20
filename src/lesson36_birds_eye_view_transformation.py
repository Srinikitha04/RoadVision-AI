"""RoadVision AI - Step 52: calibrated local ground-plane bird's-eye view."""

import json
import math
import time

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, load_cloud,
    load_calibration, write_csv
)


OUTPUT = ROOT / "outputs" / "birds_eye_view"

NEAR = 2.0
FAR = 40.0
HALF = 12.0
RES = 0.05

BW = int(round(2 * HALF / RES))
BH = int(round((FAR - NEAR) / RES))

TOL = 0.12

W, H = 1600, 900

BG = (22, 17, 13)
PANEL = (37, 29, 22)
WHITE = (240, 240, 240)
CYAN = (235, 190, 70)
GREEN = (80, 235, 100)
ORANGE = (55, 170, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# Automatic ground-plane estimation

def ground_plane(xyz, seed):

    x, y, z = xyz.T

    candidates = xyz[

        (x >= 3)
        & (x <= 35)
        & (np.abs(y) <= 10)
        & (z >= -2.7)
        & (z <= -0.9)
    ]

    if len(candidates) < 100:

        return None, {

            "candidate_points": len(candidates),

            "ground_inliers": 0,

            "inlier_fraction": 0.0,

            "plane_rmse_m": ""
        }

    rng = np.random.default_rng(seed)

    sample = candidates[

        rng.choice(

            len(candidates),

            min(4000, len(candidates)),

            replace=False
        )
    ]

    best = None

    best_count = 0

    for _ in range(100):

        p, q, r = sample[

            rng.choice(
                len(sample),
                3,
                replace=False
            )
        ]

        n = np.cross(q - p, r - p)

        if abs(n[2]) < 1e-6:

            continue

        a, b = -n[:2] / n[2]

        c = p[2] - a * p[0] - b * p[1]

        if (

            math.hypot(a, b) > 0.2

            or not (-2.6 < c < -0.9)

        ):

            continue

        count = np.count_nonzero(

            np.abs(

                sample[:, 2]

                - a * sample[:, 0]

                - b * sample[:, 1]

                - c

            ) <= TOL
        )

        if count > best_count:

            best_count = count

            best = np.array([a, b, c])

    stats = {

        "candidate_points": len(candidates),

        "ground_inliers": 0,

        "inlier_fraction": 0.0,

        "plane_rmse_m": ""
    }

    if best is None:

        return None, stats

    A = np.column_stack((

        candidates[:, :2],

        np.ones(len(candidates))
    ))

    for _ in range(2):

        keep = np.abs(

            candidates[:, 2] - A @ best

        ) <= TOL

        if keep.sum() < 100:

            return None, stats

        best = np.linalg.lstsq(

            A[keep],

            candidates[keep, 2],

            rcond=None

        )[0]

    residual = candidates[:, 2] - A @ best

    keep = np.abs(residual) <= TOL

    count = int(keep.sum())

    stats.update(

        ground_inliers=count,

        inlier_fraction=round(
            count / len(candidates),
            5
        ),

        plane_rmse_m=(

            round(

                float(
                    np.sqrt(
                        np.mean(residual[keep] ** 2)
                    )
                ),

                5

            ) if count else ""
        )
    )

    if (

        count < 100

        or count / len(candidates) < 0.35

        or math.hypot(*best[:2]) > 0.2

        or not (-2.6 < best[2] < -0.9)

        or np.ptp(candidates[keep, 0]) < 8

        or np.ptp(candidates[keep, 1]) < 3
    ):

        return None, stats

    return best, stats


# Camera-to-BEV transformation matrices

def mappings(plane, transform, K):

    a, b, c = plane

    X = np.array([

        0,
        -RES,
        FAR - RES / 2
    ])

    Y = np.array([

        -RES,
        0,
        HALF - RES / 2
    ])

    Z = (

        a * X

        + b * Y

        + np.array([0, 0, c])
    )

    M = np.vstack((

        X,

        Y,

        Z,

        [0, 0, 1]
    ))

    cam = transform[:3, :] @ M

    to_image = K @ cam

    if (

        not np.isfinite(to_image).all()

        or np.linalg.matrix_rank(to_image) != 3
    ):

        raise RuntimeError(
            "Degenerate BEV projection matrix"
        )

    to_bev = np.linalg.inv(to_image)

    return cam, to_image, to_bev


COL, ROW = np.meshgrid(

    np.arange(BW, dtype=np.float64),

    np.arange(BH, dtype=np.float64)
)


# Inverse perspective mapping

def inverse_perspective(

    image,

    plane,

    transform,

    K
):

    cam, H_image, H_bev = mappings(

        plane,

        transform,

        K
    )

    denominator = (

        H_image[2, 0] * COL

        + H_image[2, 1] * ROW

        + H_image[2, 2]
    )

    depth = (

        cam[2, 0] * COL

        + cam[2, 1] * ROW

        + cam[2, 2]
    )

    safe = np.abs(denominator) > 1e-9

    u = np.full(COL.shape, -1.0)

    v = np.full(ROW.shape, -1.0)

    np.divide(

        H_image[0, 0] * COL

        + H_image[0, 1] * ROW

        + H_image[0, 2],

        denominator,

        out=u,

        where=safe
    )

    np.divide(

        H_image[1, 0] * COL

        + H_image[1, 1] * ROW

        + H_image[1, 2],

        denominator,

        out=v,

        where=safe
    )

    h, w = image.shape[:2]

    valid = (

        safe

        & (depth > 0.1)

        & np.isfinite(u)

        & np.isfinite(v)

        & (u >= 0)

        & (u < w - 1)

        & (v >= 0)

        & (v < h - 1)
    )

    mx = np.where(
        valid, u, -1
    ).astype(np.float32)

    my = np.where(
        valid, v, -1
    ).astype(np.float32)

    bird = cv2.remap(

        image,

        mx,

        my,

        cv2.INTER_LINEAR,

        borderMode=cv2.BORDER_CONSTANT
    )

    mask = valid.astype(np.uint8) * 255

    return bird, mask, H_image, H_bev


# LiDAR top-view grid

def lidar_grid(xyz, plane):

    x, y, z = xyz.T

    mask = (

        (x >= NEAR)

        & (x < FAR)

        & (y > -HALF)

        & (y <= HALF)
    )

    pts = xyz[mask]

    col = np.floor(

        (HALF - pts[:, 1]) / RES

    ).astype(int)

    row = np.floor(

        (FAR - pts[:, 0]) / RES

    ).astype(int)

    keep = (

        (col >= 0)

        & (col < BW)

        & (row >= 0)

        & (row < BH)
    )

    col = col[keep]

    row = row[keep]

    pts = pts[keep]

    a, b, c = plane

    dz = pts[:, 2] - (

        a * pts[:, 0]

        + b * pts[:, 1]

        + c
    )

    ground = np.abs(dz) <= TOL

    above = (

        (dz > TOL)

        & (dz <= 3.0)
    )

    ground_hits = np.zeros(

        (BH, BW),

        np.uint8
    )

    above_hits = ground_hits.copy()

    ground_hits[
        row[ground],
        col[ground]
    ] = 255

    above_hits[
        row[above],
        col[above]
    ] = 255

    vis = np.full(

        (BH, BW, 3),

        BG,

        np.uint8
    )

    vis[ground_hits > 0] = GREEN

    vis[above_hits > 0] = ORANGE

    return vis, ground_hits, above_hits


# Visualization utilities

def put(

    image,

    label,

    xy,

    scale=0.65,

    color=WHITE,

    thickness=1
):

    cv2.putText(

        image,

        str(label),

        xy,

        FONT,

        scale,

        color,

        thickness,

        cv2.LINE_AA
    )


def fit(img, w, h):

    ih, iw = img.shape[:2]

    s = min(w / iw, h / ih)

    nw = max(1, round(iw * s))

    nh = max(1, round(ih * s))

    tile = np.full(

        (h, w, 3),

        PANEL,

        np.uint8
    )

    x = (w - nw) // 2

    y = (h - nh) // 2

    tile[

        y:y + nh,

        x:x + nw

    ] = cv2.resize(

        img,

        (nw, nh),

        interpolation=(

            cv2.INTER_AREA

            if s < 1

            else cv2.INTER_LINEAR
        )
    )

    return tile


def metric_view(img):

    view = img.copy()

    for dist in range(5, 40, 5):

        y = int((FAR - dist) / RES)

        cv2.line(

            view,

            (0, y),

            (BW - 1, y),

            (75, 75, 75),

            1
        )

        put(

            view,

            f"{dist}m",

            (8, y - 4),

            0.45,

            WHITE
        )

    return view


# BEV dashboard

def dashboard(

    image,

    bird,

    lidar,

    stats,

    n,

    total
):

    canvas = np.full(

        (H, W, 3),

        BG,

        np.uint8
    )

    put(

        canvas,

        "ROADVISION AI | CALIBRATED BIRD'S-EYE VIEW",

        (22, 42),

        1,

        WHITE,

        2
    )

    put(

        canvas,

        f"Frame {n}/{total}",

        (1360, 42),

        0.75,

        CYAN,

        2
    )

    put(

        canvas,

        "Original camera",

        (22, 90),

        0.74,

        CYAN
    )

    canvas[108:388, 22:722] = fit(

        image,

        700,

        280
    )

    put(

        canvas,

        "Ground-plane estimation",

        (22, 430),

        0.78,

        CYAN
    )

    labels = [

        ("Plane status", stats["plane_status"]),

        ("Ground candidates", stats["candidate_points"]),

        ("Ground inliers", stats["ground_inliers"]),

        (
            "Plane inlier fraction",
            f"{stats['inlier_fraction']:.1%}"
        ),

        (
            "Vertical residual RMSE (m)",

            stats["plane_rmse_m"]

            if stats["plane_rmse_m"] != ""

            else "N/A"
        ),

        (
            "Camera-visible BEV area",

            f"{stats['visible_fraction']:.1%}"
        ),

        (
            "Grid resolution",

            f"{RES:.2f} m / pixel"
        ),

        (
            "Forward / lateral ROI",

            f"{NEAR:g}-{FAR:g} m / +/-{HALF:g} m"
        )
    ]

    for i, (key, value) in enumerate(labels):

        put(

            canvas,

            f"{key}: {value}",

            (22, 470 + i * 38),

            0.61
        )

    put(

        canvas,

        "Camera ground-plane warp",

        (754, 90),

        0.70,

        CYAN
    )

    put(

        canvas,

        "LiDAR ground support",

        (1182, 90),

        0.70,

        CYAN
    )

    canvas[108:811, 746:1166] = fit(

        metric_view(bird),

        420,

        703
    )

    canvas[108:811, 1177:1597] = fit(

        metric_view(lidar),

        420,

        703
    )

    put(

        canvas,

        "Green: ground | Orange: above plane",

        (1178, 839),

        0.44
    )

    put(

        canvas,

        "Local planar projection only - "
        "above-ground structures may stretch; "
        "not a road segmentation map.",

        (22, 874),

        0.58,

        WHITE
    )

    return canvas


def save_png(path, image):

    if not cv2.imwrite(str(path), image):

        raise RuntimeError(
            f"Cannot save {path}"
        )


# Video verification

def verify_video(path):

    cap = cv2.VideoCapture(str(path))

    count = 0

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Cannot decode BEV video"
            )

        while True:

            ok, img = cap.read()

            if not ok:

                break

            if img.shape[:2] != (H, W):

                raise RuntimeError(
                    "BEV video size mismatch"
                )

            count += 1

    finally:

        cap.release()

    return count


# Main execution

def main():

    start = time.perf_counter()

    validate_sequence()

    transform, K = load_calibration()

    if (

        K.shape != (3, 3)

        or np.linalg.matrix_rank(K) != 3
    ):

        raise RuntimeError(
            "Invalid camera intrinsics"
        )

    for name in (

        "camera_bev",

        "visibility_masks",

        "ground_support_masks",

        "above_ground_masks"
    ):

        (OUTPUT / name).mkdir(

            parents=True,

            exist_ok=True
        )

    matrices = []

    inverses = []

    planes = []

    metrics = []

    video = OUTPUT / "bev_transformation_video.mp4"

    writer = cv2.VideoWriter(

        str(video),

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)
    )

    try:

        if not writer.isOpened():

            raise RuntimeError(
                "Cannot create BEV video"
            )

        for n, fid in enumerate(frame_ids, 1):

            image = cv2.imread(

                str(camera_files[fid])
            )

            if image is None:

                raise RuntimeError(
                    f"Cannot read {fid}"
                )

            xyz = load_cloud(fid)

            plane, stats = ground_plane(xyz, n)

            if plane is None:

                bird = np.zeros(

                    (BH, BW, 3),

                    np.uint8
                )

                mask = np.zeros(

                    (BH, BW),

                    np.uint8
                )

                lidar = bird.copy()

                ground = mask.copy()

                above = mask.copy()

                A = np.full((3, 3), np.nan)

                B = np.full((3, 3), np.nan)

                planes.append([np.nan] * 3)

                status = "unavailable"

            else:

                bird, mask, A, B = inverse_perspective(

                    image,

                    plane,

                    transform,

                    K
                )

                lidar, ground, above = lidar_grid(

                    xyz,

                    plane
                )

                planes.append(plane)

                status = (

                    "estimated"

                    if mask.any()

                    else "no_camera_visibility"
                )

            matrices.append(A)

            inverses.append(B)

            stats.update(

                frame_id=fid,

                plane_status=status,

                visible_fraction=round(

                    float(
                        np.count_nonzero(mask)
                        / mask.size
                    ),

                    5
                ),

                ground_cells=int(

                    np.count_nonzero(ground)
                ),

                above_ground_cells=int(

                    np.count_nonzero(above)
                )
            )

            metrics.append(stats)

            save_png(

                OUTPUT / "camera_bev" / f"{fid}.png",

                bird
            )

            save_png(

                OUTPUT / "visibility_masks" / f"{fid}.png",

                mask
            )

            save_png(

                OUTPUT / "ground_support_masks" / f"{fid}.png",

                ground
            )

            save_png(

                OUTPUT / "above_ground_masks" / f"{fid}.png",

                above
            )

            canvas = dashboard(

                image,

                bird,

                lidar,

                stats,

                n,

                len(frame_ids)
            )

            writer.write(canvas)

            if n == 1:

                save_png(

                    OUTPUT / "bev_dashboard.png",

                    canvas
                )

                save_png(

                    OUTPUT / "camera_bev_first_frame.png",

                    bird
                )

                save_png(

                    OUTPUT / "lidar_bev_first_frame.png",

                    lidar
                )

            print(

                f"[{n}/{len(frame_ids)}] "

                f"Frame {fid} | {status} | "

                f"visible: {stats['visible_fraction']:.1%}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    if decoded != len(frame_ids):

        raise RuntimeError(
            "BEV video frame count mismatch"
        )

    write_csv(

        OUTPUT / "bev_frame_metrics.csv",

        metrics,

        list(metrics[0])
    )

    np.savez_compressed(

        OUTPUT / "bev_transforms.npz",

        frame_ids=np.array(frame_ids),

        bev_to_image=np.array(matrices),

        image_to_bev=np.array(inverses),

        plane_z_abc=np.array(planes),

        meters_per_pixel=RES,

        forward_near_m=NEAR,

        forward_far_m=FAR,

        lateral_half_width_m=HALF
    )

    estimated = sum(

        r["plane_status"] == "estimated"

        for r in metrics
    )

    summary = {

        "project": "RoadVision AI",

        "step": 52,

        "sequence": DRIVE.name,

        "processed_frames": len(metrics),

        "decoded_video_frames": decoded,

        "video_verified": True,

        "estimated_bev_frames": estimated,

        "unavailable_bev_frames":

            len(metrics) - estimated,

        "grid_width": BW,

        "grid_height": BH,

        "meters_per_pixel": RES,

        "forward_range_m": [NEAR, FAR],

        "right_range_m": [-HALF, HALF],

        "coordinate_scope":

            "Per-frame LiDAR coordinates, "
            "no ego-motion compensation",

        "method":

            "Calibrated planar inverse perspective mapping",

        "ground_support":

            "Sparse LiDAR cells within vertical "
            "plane tolerance; not road labels",

        "purpose":

            "Research prototype, "
            "not validated for driving decisions",

        "processing_seconds":

            round(
                time.perf_counter() - start,
                2
            )
    }

    (OUTPUT / "bev_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(

        "\n========== STEP 52 BEV SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUTPUT}")

    if not estimated:

        raise RuntimeError(
            "No usable ground-plane BEV frames"
        )

    print("STEP 52 EXECUTION FINISHED")


if __name__ == "__main__":

    main()