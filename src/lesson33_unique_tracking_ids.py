"""RoadVision AI - Step 49: namespaced tracking registry and continuity audit."""

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from lesson31_sequential_frame_processing import (
    ROOT, DRIVE, FPS, camera_files, frame_ids,
    validate_sequence, draw_label, write_csv
)

SOURCE = ROOT / "outputs" / "bytetrack_tracking"
OUTPUT = ROOT / "outputs" / "unique_tracking_ids"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_registry(rows, ordered_frames, sequence, digest):

    frame_index = {
        f: i for i, f in enumerate(ordered_frames)
    }

    groups = defaultdict(list)
    keys = set()

    for row in rows:

        fid = row["frame_id"]

        if fid not in frame_index:
            raise ValueError(f"Unknown frame {fid}")

        if row["track_id"] == "":
            continue

        tid = int(row["track_id"])
        key = (fid, tid)

        if key in keys:
            raise ValueError(
                f"Duplicate ID {tid} in frame {fid}"
            )

        keys.add(key)
        groups[tid].append(row)

    registry = []
    lookup = {}

    for tid in sorted(groups):

        records = sorted(
            groups[tid],
            key=lambda r: frame_index[r["frame_id"]]
        )

        counts = Counter(r["class"] for r in records)
        confidence = defaultdict(float)

        for r in records:
            confidence[r["class"]] += float(
                r["confidence"]
            )

        dominant = sorted(
            counts,
            key=lambda c: (
                -counts[c], -confidence[c], c
            )
        )[0]

        indices = [
            frame_index[r["frame_id"]]
            for r in records
        ]

        gaps = [
            b - a - 1
            for a, b in zip(indices, indices[1:])
            if b - a > 1
        ]

        span = indices[-1] - indices[0] + 1

        uid = f"RV:{sequence}:{digest}:T{tid:06d}"
        short = f"T{tid:06d}"

        changes = sum(
            a["class"] != b["class"]
            for a, b in zip(records, records[1:])
        )

        registry.append({
            "unique_id": uid,
            "short_id": short,
            "source_track_id": tid,
            "dominant_class": dominant,
            "observed_classes": "|".join(sorted(counts)),
            "class_consistency": round(
                counts[dominant] / len(records), 4
            ),
            "class_status": (
                "consistent"
                if len(counts) == 1 else "mixed"
            ),
            "class_changes": changes,
            "first_frame": records[0]["frame_id"],
            "last_frame": records[-1]["frame_id"],
            "observations": len(records),
            "span_frames": span,
            "missing_frames_in_span": span - len(records),
            "gap_events": len(gaps),
            "max_gap_frames": max(gaps, default=0),
            "coverage_fraction": round(
                len(records) / span, 4
            ),
            "supported_range_observations": sum(
                r["range_status"] == "supported"
                for r in records
            )
        })

        previous = None

        for r, index in zip(records, indices):

            gap = (
                0 if previous is None
                else index - previous - 1
            )

            lifecycle = (
                "new" if previous is None
                else ("returning" if gap else "continuing")
            )

            lookup[(r["frame_id"], tid)] = {
                "unique_id": uid,
                "short_id": short,
                "dominant_class": dominant,
                "class_status": (
                    "consistent"
                    if len(counts) == 1 else "mixed"
                ),
                "lifecycle": lifecycle,
                "gap_frames": gap
            }

            previous = index

    enhanced = []

    for row in rows:

        info = (
            lookup.get((
                row["frame_id"],
                int(row["track_id"])
            ))
            if row["track_id"] != "" else None
        )

        enhanced.append({
            **row,
            **(info or {
                "unique_id": "",
                "short_id": "",
                "dominant_class": "",
                "class_status": "unassigned",
                "lifecycle": "unassigned",
                "gap_frames": ""
            })
        })

    enhanced.sort(
        key=lambda r: (
            frame_index[r["frame_id"]],
            int(r["track_id"])
            if r["track_id"] != "" else -1
        )
    )

    return registry, enhanced


def uid_color(track_id):

    palette = [
        (80, 235, 100),
        (40, 180, 255),
        (255, 180, 50),
        (220, 95, 250),
        (255, 230, 80),
        (90, 125, 255),
        (200, 240, 70),
        (210, 170, 255)
    ]

    return palette[track_id % len(palette)]


def render_video(rows, digest):

    groups = defaultdict(list)

    for row in rows:
        groups[row["frame_id"]].append(row)

    video = OUTPUT / "unique_ids_video.mp4"

    writer = None
    size = None

    try:

        for n, fid in enumerate(frame_ids, 1):

            image = cv2.imread(str(camera_files[fid]))

            if image is None:
                raise RuntimeError(
                    f"Cannot read frame {fid}"
                )

            occupied = []
            active = 0

            for row in groups[fid]:

                x1, y1, x2, y2 = (
                    int(row[k])
                    for k in ("x1", "y1", "x2", "y2")
                )

                tid = (
                    int(row["track_id"])
                    if row["track_id"] != "" else None
                )

                color = (
                    uid_color(tid)
                    if tid is not None
                    else (155, 155, 155)
                )

                active += tid is not None

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    row["short_id"] or "ID pending"
                ) + " | " + row["class"]

                if row["class_status"] == "mixed":
                    label += "*"

                if row["range_m"] != "":

                    label += (
                        f" | {float(row['range_m']):.1f}m"
                    )

                    if row["range_status"] == "provisional":
                        label += "?"

                else:
                    label += " | N/A"

                draw_label(
                    image, label,
                    x1, y1, color, occupied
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
                "ROADVISION AI | UNIQUE TRACK IDENTITIES",
                (14, 29),
                font,
                0.68,
                (245, 245, 245),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                canvas,
                f"Frame {n}/{len(frame_ids)} | "
                f"Active IDs: {active} | "
                f"Registry: {digest[:12]}",
                (14, h + 65),
                font,
                0.50,
                (120, 240, 180),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                canvas,
                "* Mixed class history | ? Provisional range | "
                "IDs scoped to this tracking result",
                (14, h + 86),
                font,
                0.45,
                (215, 215, 220),
                1,
                cv2.LINE_AA
            )

            ch, cw = canvas.shape[:2]

            if ch % 2 or cw % 2:

                canvas = cv2.copyMakeBorder(
                    canvas,
                    0, ch % 2, 0, cw % 2,
                    cv2.BORDER_CONSTANT,
                    value=(14, 19, 28)
                )

            current_size = (
                canvas.shape[1],
                canvas.shape[0]
            )

            if writer is None:

                size = current_size

                writer = cv2.VideoWriter(
                    str(video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    FPS,
                    size
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        "Cannot create identity video"
                    )

            if size != current_size:
                raise RuntimeError("Frame size changed")

            writer.write(canvas)

            print(
                f"[{n}/{len(frame_ids)}] "
                f"Frame {fid} | Registered IDs: {active}"
            )

    finally:

        if writer is not None:
            writer.release()

    capture = cv2.VideoCapture(str(video))
    decoded = 0

    try:

        while capture.read()[0]:
            decoded += 1

    finally:
        capture.release()

    return decoded


def make_dashboard(registry, enhanced, summary):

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
        "RoadVision AI | Unique Tracking IDs",
        fontsize=23,
        fontweight="bold"
    )

    for a in ax.flat:
        a.set_facecolor("#151e2a")
        a.grid(alpha=0.18)

    ax[0, 0].bar(
        [
            "Distinct IDs",
            "Multi-frame IDs",
            "Single-frame IDs"
        ],
        [
            summary["distinct_unique_ids"],
            summary["multi_frame_ids"],
            summary["single_frame_ids"]
        ],
        color=[
            "#36b5e9",
            "#4df3a1",
            "#ffb45b"
        ]
    )

    ax[0, 0].set_title("Track ID observations")

    ax[0, 1].bar(
        ["Consistent", "Mixed"],
        [
            summary["consistent_class_ids"],
            summary["mixed_class_ids"]
        ],
        color=["#4df3a1", "#ffb45b"]
    )

    ax[0, 1].set_title(
        "Class consistency (not accuracy)"
    )

    class_counts = Counter(
        r["dominant_class"] for r in registry
    )

    ax[1, 0].barh(
        list(class_counts.keys()),
        list(class_counts.values()),
        color="#36b5e9"
    )

    ax[1, 0].set_title(
        "Dominant class by registered ID"
    )

    top = sorted(
        registry,
        key=lambda r: -r["observations"]
    )[:15]

    frame_index = {
        f: i for i, f in enumerate(frame_ids)
    }

    times = defaultdict(list)

    for r in enhanced:

        if r["unique_id"]:

            times[r["unique_id"]].append(
                frame_index[r["frame_id"]]
            )

    for y, r in enumerate(top):

        color = (
            "#ffb45b"
            if r["class_status"] == "mixed"
            else "#4df3a1"
        )

        ax[1, 1].scatter(
            times[r["unique_id"]],
            [y] * len(times[r["unique_id"]]),
            s=8,
            color=color
        )

    ax[1, 1].set_yticks(
        list(range(len(top)))
    )

    ax[1, 1].set_yticklabels(
        [r["short_id"] for r in top]
    )

    ax[1, 1].invert_yaxis()

    ax[1, 1].set_xlabel("Frame index")

    ax[1, 1].set_title(
        "Observation continuity | Top 15 IDs"
    )

    fig.text(
        0.5,
        0.015,
        "Result-scoped identities | "
        "Tracker associations, not ground truth",
        ha="center",
        color="#b8c7d6"
    )

    fig.tight_layout(
        rect=(0, 0.04, 1, 0.94)
    )

    fig.savefig(
        OUTPUT / "identity_dashboard.png",
        dpi=150
    )

    plt.close(fig)


def main():

    started = time.perf_counter()

    validate_sequence()

    source_summary = json.loads(
        (SOURCE / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    rows = read_csv(
        SOURCE / "tracked_objects.csv"
    )

    frames = read_csv(
        SOURCE / "tracking_frames.csv"
    )

    if (
        not source_summary["video_verified"]
        or [r["frame_id"] for r in frames] != frame_ids
    ):
        raise RuntimeError(
            "Step 48 sequence validation failed"
        )

    sequence = DRIVE.name

    digest = hashlib.sha256(
        (SOURCE / "tracked_objects.csv").read_bytes()
    ).hexdigest()

    registry, enhanced = build_registry(
        rows, frame_ids, sequence, digest
    )

    if (
        not registry
        or len(registry) != source_summary["distinct_track_ids"]
    ):
        raise RuntimeError(
            "Track count mismatch with Step 48"
        )

    if (
        sum(r["observations"] for r in registry)
        != source_summary["tracked_observations"]
    ):
        raise RuntimeError(
            "Track observation count mismatch with Step 48"
        )

    if len({
        r["unique_id"] for r in registry
    }) != len(registry):

        raise RuntimeError(
            "Non-unique registry key"
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    write_csv(
        OUTPUT / "track_registry.csv",
        registry,
        list(registry[0].keys())
    )

    write_csv(
        OUTPUT / "unique_track_observations.csv",
        enhanced,
        list(enhanced[0].keys())
    )

    decoded = render_video(
        enhanced, digest
    )

    summary = {
        "project": "RoadVision AI",
        "step": 49,
        "sequence": sequence,
        "tracking_result_sha256": digest,
        "distinct_unique_ids": len(registry),

        "observations": sum(
            r["observations"] for r in registry
        ),

        "multi_frame_ids": sum(
            r["observations"] > 1 for r in registry
        ),

        "single_frame_ids": sum(
            r["observations"] == 1 for r in registry
        ),

        "consistent_class_ids": sum(
            r["class_status"] == "consistent"
            for r in registry
        ),

        "mixed_class_ids": sum(
            r["class_status"] == "mixed"
            for r in registry
        ),

        "ids_with_frame_gaps": sum(
            r["gap_events"] > 0 for r in registry
        ),

        "unassigned_observations": sum(
            not r["unique_id"] for r in enhanced
        ),

        "decoded_video_frames": decoded,

        "video_verified": decoded == len(frame_ids),

        "registry_unique": True,

        "identity_scope":
            "Sequence plus exact tracking-result hash; "
            "no cross-run re-identification",

        "purpose":
            "Research prototype, not validated "
            "for driving decisions",

        "processing_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    make_dashboard(
        registry, enhanced, summary
    )

    (OUTPUT / "identity_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 49 IDENTITY SUMMARY =========="
    )

    for k, v in summary.items():
        print(f"{k}: {v}")

    print(f"Outputs saved: {OUTPUT}")

    if not summary["video_verified"]:
        raise RuntimeError(
            "Identity video verification failed"
        )

    print("STEP 49 EXECUTION FINISHED")


if __name__ == "__main__":
    main()