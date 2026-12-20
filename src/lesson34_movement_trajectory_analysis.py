"""RoadVision AI | Step 50: sensor-relative trajectory analysis."""

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from statistics import median

import cv2

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, frame_ids, camera_files,
    validate_sequence, draw_label, write_csv
)

from lesson33_unique_tracking_ids import (
    read_csv, uid_color
)

SOURCE = ROOT / "outputs" / "unique_tracking_ids"
OUTPUT = ROOT / "outputs" / "movement_trajectory_analysis"


# Timestamp processing

def get_times(ids, path):

    numbers = [int(f) for f in ids]

    if path.is_file():

        try:

            lines = path.read_text(
                encoding="utf-8"
            ).splitlines()

            if (
                numbers == list(range(len(ids)))
                and len(lines) == len(ids)
            ):

                stamps = [
                    datetime.fromisoformat(s.strip())
                    for s in lines
                ]

                seconds = [
                    (s - stamps[0]).total_seconds()
                    for s in stamps
                ]

                if all(
                    b > a
                    for a, b in zip(seconds, seconds[1:])
                ):

                    return (
                        dict(zip(ids, seconds)),
                        "LiDAR timestamps"
                    )

        except (ValueError, OSError):
            pass

    print("Timing notice: using nominal frame interval.")

    return {
        f: (n - numbers[0]) / FPS
        for f, n in zip(ids, numbers)
    }, "nominal FPS"


def number(value):

    try:

        n = float(value)

        return n if math.isfinite(n) else None

    except (TypeError, ValueError):

        return None


# Movement and trajectory processing

def analyze(rows, times):

    groups = defaultdict(list)
    seen = set()

    for row in rows:

        fid = row["frame_id"]
        uid = row["unique_id"]

        if fid not in times:

            raise ValueError(
                f"Unknown frame: {fid}"
            )

        if uid:

            key = (uid, fid)

            if key in seen:

                raise ValueError(
                    f"Duplicate observation: {key}"
                )

            seen.add(key)

        groups[uid].append(row)

    result = []
    tracks = []

    for uid, records in groups.items():

        records.sort(
            key=lambda r: times[r["frame_id"]]
        )

        previous = None
        track_rows = []

        for row in records:

            fid = row["frame_id"]
            r = dict(row)

            r.update({
                "time_s": round(times[fid], 6),
                "interval_s": "",
                "range_change_m": "",
                "range_rate_mps": "",
                "sensor_xy_shift_m": "",

                "motion_pair_status": (
                    "unassigned" if not uid
                    else "first_observation"
                )
            })

            if uid and previous is not None:

                last = previous["frame_id"]

                dt = times[fid] - times[last]

                r["interval_s"] = round(dt, 6)

                a = number(previous["range_m"])
                b = number(row["range_m"])

                if int(fid) != int(last) + 1:

                    r["motion_pair_status"] = "frame_gap"

                elif dt <= 0:

                    r["motion_pair_status"] = (
                        "invalid_interval"
                    )

                elif (
                    a is None or b is None
                    or a < 0 or b < 0
                ):

                    r["motion_pair_status"] = (
                        "missing_range"
                    )

                elif row["class"] != previous["class"]:

                    r["motion_pair_status"] = (
                        "class_changed"
                    )

                else:

                    r["range_change_m"] = round(
                        b - a, 4
                    )

                    r["range_rate_mps"] = round(
                        (b - a) / dt, 4
                    )

                    xy = [
                        number(s[k])
                        for s in (previous, row)
                        for k in (
                            "center_x_m",
                            "center_y_m"
                        )
                    ]

                    if all(v is not None for v in xy):

                        r["sensor_xy_shift_m"] = round(
                            math.hypot(
                                xy[2] - xy[0],
                                xy[3] - xy[1]
                            ), 4
                        )

                    supported = (
                        previous["range_status"]
                        == row["range_status"]
                        == "supported"

                        and row["class_status"]
                        == "consistent"
                    )

                    r["motion_pair_status"] = (
                        "supported_pair"
                        if supported
                        else "provisional_pair"
                    )

            result.append(r)

            track_rows.append(r)

            previous = row

        if uid:

            reliable = [
                r["range_rate_mps"]
                for r in track_rows
                if r["motion_pair_status"]
                == "supported_pair"
            ]

            provisional = sum(
                r["motion_pair_status"]
                == "provisional_pair"
                for r in track_rows
            )

            tracks.append({

                "unique_id": uid,

                "short_id": records[0]["short_id"],

                "dominant_class":
                    records[0]["dominant_class"],

                "class_status":
                    records[0]["class_status"],

                "observations": len(records),

                "supported_pairs": len(reliable),

                "provisional_pairs": provisional,

                "median_supported_range_rate_mps": (
                    round(median(reliable), 4)
                    if reliable else ""
                ),

                "first_frame": records[0]["frame_id"],

                "last_frame": records[-1]["frame_id"]

            })

    result.sort(
        key=lambda r: (
            times[r["frame_id"]],
            r["short_id"]
        )
    )

    tracks.sort(
        key=lambda r: r["short_id"]
    )

    return result, tracks


# Trajectory dashboard

def make_dashboard(rows, tracks):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.style.use("dark_background")

    fig, ax = plt.subplots(
        2, 2,
        figsize=(15, 8),
        facecolor="#10151f"
    )

    fig.suptitle(
        "RoadVision AI | Movement & Trajectory Analysis",
        fontsize=22,
        fontweight="bold"
    )

    groups = defaultdict(list)

    for r in rows:

        if r["unique_id"]:

            groups[r["unique_id"]].append(r)

    top = sorted(
        tracks,
        key=lambda t: -t["observations"]
    )[:6]

    for i, track in enumerate(top):

        color = f"C{i}"

        label = (
            track["short_id"]
            + " "
            + track["dominant_class"]
        )

        data = groups[track["unique_id"]]

        first_range = True
        first_xy = True

        for r in data:

            rng = number(r["range_m"])

            x = number(r["center_x_m"])
            y = number(r["center_y_m"])

            if rng is None or rng < 0:

                continue

            supported = (
                r["range_status"] == "supported"
                and r["class_status"] == "consistent"
            )

            marker = "o" if supported else "x"

            ax[0, 0].scatter(
                r["time_s"],
                rng,
                color=color,
                marker=marker,
                s=12,
                label=label if first_range else None
            )

            first_range = False

            if x is not None and y is not None:

                ax[0, 1].scatter(
                    -y,
                    x,
                    color=color,
                    marker=marker,
                    s=12,
                    label=label if first_xy else None
                )

                first_xy = False

    ax[0, 0].set(
        title="Range observations | Top 6 IDs",
        xlabel="Elapsed time (s)",
        ylabel="LiDAR range (m)"
    )

    ax[0, 1].set(
        title="Sensor-relative XY observations | Top 6 IDs",
        xlabel="Right / left position (m)",
        ylabel="Forward position (m)"
    )

    ax[0, 1].set_aspect(
        "equal",
        adjustable="datalim"
    )

    ax[0, 1].scatter(
        0, 0,
        marker="+",
        color="white",
        s=80
    )

    for a in ax[0]:

        if a.get_legend_handles_labels()[0]:

            a.legend(fontsize=8)

    counts = Counter(
        r["motion_pair_status"] for r in rows
    )

    ax[1, 0].barh(
        list(counts),
        list(counts.values()),
        color="#39bcec"
    )

    ax[1, 0].set_title(
        "Motion pair availability"
    )

    eligible = sorted(
        tracks,
        key=lambda t: -t["supported_pairs"]
    )[:10]

    eligible = [
        t for t in eligible
        if t["supported_pairs"]
    ]

    if eligible:

        ax[1, 1].barh(
            [t["short_id"] for t in eligible],

            [
                t["median_supported_range_rate_mps"]
                for t in eligible
            ],

            color="#52dfae"
        )

    else:

        ax[1, 1].text(
            0.5,
            0.5,
            "No supported consecutive pairs",
            transform=ax[1, 1].transAxes,
            ha="center"
        )

    ax[1, 1].axvline(
        0,
        color="white",
        linewidth=1
    )

    ax[1, 1].set(
        title="Median supported range rate | Top IDs",
        xlabel=(
            "Range change rate (m/s), "
            "negative = decreasing range"
        )
    )

    for a in ax.flat:

        a.set_facecolor("#151e2a")

        a.grid(alpha=0.18)

    fig.text(
        0.5,
        0.015,

        "Circles: supported range | "
        "Crosses: provisional/mixed | "
        "Moving sensor, no ego compensation; "
        "not absolute object speed",

        ha="center",
        fontsize=10
    )

    fig.tight_layout(
        rect=(0, 0.045, 1, 0.94)
    )

    fig.savefig(
        OUTPUT / "trajectory_dashboard.png",
        dpi=150
    )

    plt.close(fig)


# Trajectory video generation

def render_video(rows):

    groups = defaultdict(list)

    trails = {}

    for r in rows:

        groups[r["frame_id"]].append(r)

    path = OUTPUT / "trajectory_video.mp4"

    writer = None
    size = None

    try:

        for n, fid in enumerate(frame_ids, 1):

            image = cv2.imread(
                str(camera_files[fid])
            )

            if image is None:

                raise RuntimeError(
                    f"Cannot read {fid}"
                )

            occupied = []

            for r in groups[fid]:

                uid = r["unique_id"]

                color = (
                    uid_color(int(r["track_id"]))
                    if uid else (155, 155, 155)
                )

                x1, y1, x2, y2 = (
                    int(r[k])
                    for k in (
                        "x1", "y1", "x2", "y2"
                    )
                )

                center = (
                    int(round(float(r["center_u"]))),
                    int(round(float(r["center_v"])))
                )

                if uid:

                    last, cls, points = trails.get(
                        uid,
                        (None, None, [])
                    )

                    if (
                        last is None
                        or int(fid) != last + 1
                        or cls != r["class"]
                    ):

                        points = []

                    points = (
                        points + [center]
                    )[-12:]

                    trails[uid] = (
                        int(fid),
                        r["class"],
                        points
                    )

                    for a, b in zip(
                        points, points[1:]
                    ):

                        cv2.line(
                            image,
                            a,
                            b,
                            color,
                            2,
                            cv2.LINE_AA
                        )

                    cv2.circle(
                        image,
                        center,
                        3,
                        color,
                        -1
                    )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    r["short_id"] or "ID pending"
                ) + " " + r["class"]

                if r["class_status"] == "mixed":

                    label += "*"

                if r["range_m"] != "":

                    label += (
                        f" | {float(r['range_m']):.1f}m"
                    )

                    if r["range_status"] != "supported":

                        label += "?"

                else:

                    label += " | N/A"

                rate = r["range_rate_mps"]

                if rate != "":

                    label += (
                        f" | dR {rate:+.1f}m/s"
                    )

                    if (
                        r["motion_pair_status"]
                        != "supported_pair"
                    ):

                        label += "?"

                draw_label(
                    image,
                    label,
                    x1,
                    y1,
                    color,
                    occupied
                )

            h, w = image.shape[:2]

            canvas = cv2.copyMakeBorder(
                image,
                44, 58, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(14, 19, 28)
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            cv2.putText(
                canvas,

                "ROADVISION AI | SENSOR-RELATIVE TRAJECTORIES",

                (12, 28),
                font,
                0.65,
                (245, 245, 245),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                canvas,

                f"Frame {n}/{len(frame_ids)} | "
                "Image trails: last 12 consecutive observations",

                (12, h + 65),
                font,
                0.46,
                (120, 240, 180),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                canvas,

                "dR = range-rate estimate | "
                "? provisional | * mixed class | "
                "Not absolute speed",

                (12, h + 86),
                font,
                0.43,
                (215, 215, 220),
                1,
                cv2.LINE_AA
            )

            ch, cw = canvas.shape[:2]

            if ch % 2 or cw % 2:

                canvas = cv2.copyMakeBorder(
                    canvas,
                    0,
                    ch % 2,
                    0,
                    cw % 2,

                    cv2.BORDER_CONSTANT,

                    value=(14, 19, 28)
                )

            current = (
                canvas.shape[1],
                canvas.shape[0]
            )

            if writer is None:

                size = current

                writer = cv2.VideoWriter(
                    str(path),

                    cv2.VideoWriter_fourcc(*"mp4v"),

                    FPS,

                    size
                )

                if not writer.isOpened():

                    raise RuntimeError(
                        "Cannot create trajectory video"
                    )

            if size != current:

                raise RuntimeError(
                    "Frame dimensions changed"
                )

            writer.write(canvas)

            print(
                f"[{n}/{len(frame_ids)}] "
                "Trajectories rendered"
            )

    finally:

        if writer is not None:

            writer.release()

    capture = cv2.VideoCapture(str(path))

    decoded = 0

    try:

        while capture.read()[0]:

            decoded += 1

    finally:

        capture.release()

    return decoded


# Main execution

def main():

    start = time.perf_counter()

    validate_sequence()

    source = json.loads(
        (SOURCE / "identity_summary.json").read_text(
            encoding="utf-8"
        )
    )

    rows = read_csv(
        SOURCE / "unique_track_observations.csv"
    )

    registry = read_csv(
        SOURCE / "track_registry.csv"
    )

    digest = hashlib.sha256(
        (
            ROOT
            / "outputs"
            / "bytetrack_tracking"
            / "tracked_objects.csv"
        ).read_bytes()
    ).hexdigest()

    if (
        not source["video_verified"]

        or not source["registry_unique"]

        or source["tracking_result_sha256"] != digest
    ):

        raise RuntimeError(
            "Step 49 validation failed; "
            "rerun Step 49 if needed"
        )

    ids = {
        r["unique_id"]
        for r in rows
        if r["unique_id"]
    }

    if (
        ids != {
            r["unique_id"] for r in registry
        }

        or len(ids) != len(registry)

        or len(ids) != source["distinct_unique_ids"]

        or sum(
            bool(r["unique_id"]) for r in rows
        ) != source["observations"]
    ):

        raise RuntimeError(
            "Track registry mismatch"
        )

    times, timing = get_times(
        frame_ids,

        DRIVE
        / "velodyne_points"
        / "timestamps.txt"
    )

    observations, tracks = analyze(
        rows, times
    )

    if not tracks:

        raise RuntimeError(
            "No registered tracks"
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    write_csv(

        OUTPUT / "motion_observations.csv",

        observations,

        list(observations[0])
    )

    write_csv(

        OUTPUT / "trajectory_tracks.csv",

        tracks,

        list(tracks[0])
    )

    make_dashboard(
        observations,
        tracks
    )

    decoded = render_video(
        observations
    )

    status = Counter(

        r["motion_pair_status"]

        for r in observations
    )

    summary = {

        "project": "RoadVision AI",

        "step": 50,

        "timing_source": timing,

        "tracks": len(tracks),

        "observations": len(observations),

        "supported_pairs":
            status["supported_pair"],

        "provisional_pairs":
            status["provisional_pair"],

        "motion_pair_status_counts":
            dict(status),

        "decoded_video_frames":
            decoded,

        "video_verified":
            decoded == len(frame_ids),

        "ego_motion_compensated":
            False,

        "range_rate_definition":
            "Consecutive median LiDAR ranges "
            "difference / time",

        "scope":
            "Sensor-relative estimates; "
            "not ground-truth object speed",

        "processing_seconds":
            round(
                time.perf_counter() - start,
                2
            )
    }

    (OUTPUT / "trajectory_summary.json").write_text(

        json.dumps(summary, indent=2),

        encoding="utf-8"
    )

    print(
        "\n========== STEP 50 TRAJECTORY SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(
        f"Outputs saved: {OUTPUT}"
    )

    if not summary["video_verified"]:

        raise RuntimeError(
            "Video verification failed"
        )

    print(
        "STEP 50 EXECUTION FINISHED"
    )


if __name__ == "__main__":

    main()