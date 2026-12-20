"""RoadVision AI - Step 62: consolidated annotation QA."""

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
    W, H, BG, PANEL, WHITE, CYAN, GREEN, ORANGE,
    put, fit, save_png, verify_video
)

from lesson42_annotation_schema_validation import (
    read_json, read_csv, require
)


BASE = ROOT / "outputs"

OUT = BASE / "final_annotation_qa"

RED = (65, 75, 245)

GRAY = (155, 155, 155)


CONFIG = [
    (
        58,
        "Schema",
        "annotation_schema_validation",
        "annotation_schema",
        "schema_validation_passed"
    ),
    (
        59,
        "Record integrity",
        "annotation_completeness",
        "annotation_completeness",
        "record_integrity_passed"
    ),
    (
        60,
        "Geometry",
        "annotation_geometry_validation",
        "annotation_geometry",
        "geometry_integrity_passed"
    ),
    (
        61,
        "Temporal",
        "temporal_annotation_quality",
        "temporal_annotation",
        "temporal_integrity_passed"
    )
]


ISSUE_COLS = [
    "step",
    "frame_id",
    "source",
    "issue_code",
    "severity",
    "occurrences",
    "record_id",
    "related_record_id",
    "previous_frame_id",
    "value",
    "detail",
    "priority"
]


def priority(severity, code):

    if severity == "error":
        return "P1"

    if code == "near_duplicate_line":
        return "P3"

    return "P2"


def normalize(step, row, input_issue=False):

    severity = (
        "error" if step == 58
        else row["severity"]
    )

    require(
        severity in ("error", "review"),
        "Unknown severity"
    )

    code = (
        row.get("issue_codes")
        if step == 58
        else row.get("issue_code")
    )

    if input_issue:
        code = row["issue"]

    require(
        bool(code),
        "Missing issue code"
    )

    count = int(
        row.get("occurrences", 1)
    )

    require(
        count > 0,
        "Invalid occurrence count"
    )

    detail = row.get("detail", "")

    if input_issue:

        detail = (
            f"expected={row.get('expected_records', '')}; "
            f"actual={row.get('actual_records', '')}"
        )

    elif step == 58:

        detail = row.get("layer", "")

    return dict(
        step=step,
        frame_id=row.get("frame_id", ""),
        source=row["source"],
        issue_code=code,
        severity=severity,
        occurrences=count,
        record_id=row.get(
            "record_id",
            row.get("unique_id", "")
        ),
        related_record_id=row.get(
            "related_record_id", ""
        ),
        previous_frame_id=row.get(
            "previous_frame_id", ""
        ),
        value=row.get("value", ""),
        detail=detail,
        priority=priority(severity, code)
    )


def load_audits():

    all_issues = []
    reports = []
    summaries = {}

    for step, name, folder, prefix, pass_key in CONFIG:

        path = BASE / folder

        s = read_json(
            path / f"{prefix}_summary.json"
        )

        require(
            s["step"] == step
            and s["sequence"] == DRIVE.name
            and s["video_verified"]
            and s["processed_frames"]
            == s["decoded_video_frames"]
            == len(frame_ids),
            f"Step {step} prerequisite incomplete"
        )

        raw = read_csv(
            path / f"{prefix}_issues.csv"
        )

        issues = [
            normalize(step, r)
            for r in raw
        ]

        if step == 58:

            extra = read_csv(
                path / "annotation_schema_input_issues.csv"
            )

            require(
                len(raw) == s["flagged_records"]
                and len(extra) == s["input_count_mismatches"],
                "Step 58 issue counts mismatch"
            )

            issues.extend(
                normalize(step, r, True)
                for r in extra
            )

            errors_expected = (
                s["flagged_records"]
                + s["input_count_mismatches"]
            )

            reviews_expected = 0

        elif step == 59:

            require(
                len(raw) == s["issue_events"],
                "Step 59 event count mismatch"
            )

            errors_expected = s["integrity_flag_occurrences"]

            reviews_expected = s["review_flag_occurrences"]

        elif step == 60:

            errors_expected = s["geometry_integrity_flags"]

            reviews_expected = s["review_pair_flags"]

        else:

            errors_expected = s["integrity_flags"]

            reviews_expected = s["review_flags"]

        errors = sum(
            r["occurrences"]
            for r in issues
            if r["severity"] == "error"
        )

        reviews = sum(
            r["occurrences"]
            for r in issues
            if r["severity"] == "review"
        )

        require(
            (errors, reviews)
            == (errors_expected, reviews_expected),
            f"Step {step} summary and issues CSV differ"
        )

        require(
            s[pass_key] == (errors == 0),
            f"Step {step} pass status differs"
        )

        reports.append(dict(
            step=step,
            module=name,
            integrity_passed=errors == 0,
            integrity_flags=errors,
            review_flags=reviews,
            issue_rows=len(issues),
            status=(
                "INTEGRITY FAIL"
                if errors
                else "REVIEW PENDING"
                if reviews
                else "CHECKS PASSED"
            )
        ))

        all_issues.extend(issues)

        summaries[step] = s

    return all_issues, reports, summaries


def make_queue(issues, ids, checked):

    frames = defaultdict(Counter)

    for r in issues:

        fid = (
            r["frame_id"]
            if r["frame_id"] in checked
            else "GLOBAL"
        )

        c = frames[fid]

        n = r["occurrences"]

        c[f"step{r['step']}_{r['severity']}"] += n

        c[r["priority"]] += n

    queue = []

    keys = list(ids)

    if frames["GLOBAL"]:

        keys.append("GLOBAL")

    for fid in keys:

        c = frames[fid]

        p = (
            "P1" if c["P1"]
            else "P2" if c["P2"]
            else "P3" if c["P3"]
            else "P4"
        )

        row = dict(
            frame_id=fid,
            schema_checked_records=checked.get(fid, 0),
            integrity_flags=c["P1"],
            other_review_flags=c["P2"],
            gis_line_review_pairs=c["P3"],
            review_flags=c["P2"] + c["P3"],
            priority=p
        )

        for step in range(58, 62):

            for severity in ("error", "review"):

                key = f"step{step}_{severity}"

                row[key] = c[key]

        queue.append(row)

    queue.sort(
        key=lambda r: (
            r["priority"],
            -r["integrity_flags"],
            -r["other_review_flags"],
            -r["gis_line_review_pairs"],
            r["frame_id"]
        )
    )

    for rank, row in enumerate(queue, 1):

        row["review_rank"] = rank

    return queue


def make_sample(queue):

    sample = []

    for p, limit in (
        ("P1", 6),
        ("P2", 8),
        ("P3", 4),
        ("P4", 4)
    ):

        candidates = [
            r for r in queue
            if r["priority"] == p
            and r["frame_id"] != "GLOBAL"
        ]

        if p == "P4" and len(candidates) > limit:

            indices = np.linspace(
                0,
                len(candidates) - 1,
                limit,
                dtype=int
            )

            chosen = [
                candidates[i]
                for i in indices
            ]

        else:

            chosen = candidates[:limit]

        for r in chosen:

            sample.append({
                **r,
                "sample_reason": (
                    "Baseline manual check"
                    if p == "P4"
                    else "Investigate integrity flag"
                    if p == "P1"
                    else "Targeted review; not confirmed error"
                )
            })

    return sample


def dashboard(
    image,
    row,
    reports,
    n,
    total_checked
):

    canvas = np.full(
        (H, W, 3),
        BG,
        np.uint8
    )

    put(
        canvas,
        "ROADVISION AI | FINAL ANNOTATION QA",
        (24, 43),
        1.0,
        WHITE,
        2
    )

    put(
        canvas,
        f"Frame {n}/{len(frame_ids)}",
        (1370, 43),
        .68,
        CYAN
    )

    for j, r in enumerate(reports):

        x = 20 + j * 395

        cv2.rectangle(
            canvas,
            (x, 70),
            (x + 380, 177),
            PANEL,
            -1
        )

        put(
            canvas,
            f"Step {r['step']} | {r['module']}",
            (x + 12, 94),
            .62,
            CYAN
        )

        color = (
            RED if r["integrity_flags"]
            else ORANGE if r["review_flags"]
            else GREEN
        )

        put(
            canvas,
            r["status"],
            (x + 12, 128),
            .68,
            color,
            2
        )

        put(
            canvas,
            f"Integrity: {r['integrity_flags']:,} | Review: {r['review_flags']:,}",
            (x + 12, 157),
            .55,
            WHITE
        )

    put(
        canvas,
        "Recorded camera frame",
        (24, 222),
        .72,
        CYAN
    )

    canvas[242:670, 20:980] = fit(
        image,
        960,
        428
    )

    put(
        canvas,
        "Current frame review counts",
        (1015, 222),
        .72,
        CYAN
    )

    for j, r in enumerate(reports):

        step = r["step"]

        e = row[f"step{step}_error"]

        v = row[f"step{step}_review"]

        y = 265 + j * 87

        put(
            canvas,
            f"{step} | {r['module']}",
            (1015, y),
            .66,
            WHITE
        )

        put(
            canvas,
            f"Integrity: {e}     Review: {v}",
            (1015, y + 34),
            .68,
            RED if e else ORANGE if v else GREEN,
            2
        )

    p = row["priority"]

    color = (
        RED if p == "P1"
        else ORANGE if p in ("P2", "P3")
        else GREEN
    )

    put(
        canvas,
        f"Review priority: {p} | Queue rank: {row['review_rank']}",
        (24, 719),
        .78,
        color,
        2
    )

    put(
        canvas,
        f"Schema records checked: {row['schema_checked_records']:,} | "
        f"Sequence total: {total_checked:,}",
        (24, 761),
        .66,
        WHITE
    )

    put(
        canvas,
        f"GIS line review pairs: {row['gis_line_review_pairs']:,}",
        (1015, 625),
        .64,
        ORANGE
    )

    put(
        canvas,
        f"Other review flags: {row['other_review_flags']:,}",
        (1015, 665),
        .64,
        ORANGE
    )

    put(
        canvas,
        f"Integrity flags: {row['integrity_flags']:,}",
        (1015, 704),
        .74,
        RED if row["integrity_flags"] else GREEN,
        2
    )

    put(
        canvas,
        "P1: integrity | P2: other review | P3: GIS line review | P4: no recorded flags",
        (24, 820),
        .57,
        WHITE
    )

    put(
        canvas,
        "Counts combine audit occurrences, not unique defects. No semantic accuracy or driving validation.",
        (24, 865),
        .57,
        WHITE
    )

    return canvas


def main():

    started = time.perf_counter()

    validate_sequence()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUT / "final_annotation_qa_summary.json").unlink(
        missing_ok=True
    )

    issues, reports, summaries = load_audits()

    schema = read_csv(
        BASE
        / "annotation_schema_validation"
        / "annotation_schema_frame_metrics.csv"
    )

    require(
        [r["frame_id"] for r in schema] == frame_ids,
        "Schema frame manifest mismatch"
    )

    checked = {
        r["frame_id"]: int(r["total_records"])
        for r in schema
    }

    total_checked = summaries[58]["checked_records"]

    queue = make_queue(
        issues,
        frame_ids,
        checked
    )

    sample = make_sample(queue)

    errors = sum(
        r["integrity_flags"]
        for r in reports
    )

    reviews = sum(
        r["review_flags"]
        for r in reports
    )

    require(
        sum(r["integrity_flags"] for r in queue) == errors
        and sum(r["review_flags"] for r in queue) == reviews,
        "Consolidated issue count mismatch"
    )

    by_frame = {
        r["frame_id"]: r
        for r in queue
    }

    best = next(
        r["frame_id"]
        for r in queue
        if r["frame_id"] != "GLOBAL"
    )

    video = OUT / "final_annotation_qa_video.mp4"

    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H)
    )

    try:

        require(
            writer.isOpened(),
            "Cannot create final QA video"
        )

        for n, fid in enumerate(frame_ids, 1):

            image = cv2.imread(
                str(camera_files[fid])
            )

            require(
                image is not None,
                f"Cannot read camera frame {fid}"
            )

            row = by_frame[fid]

            canvas = dashboard(
                image,
                row,
                reports,
                n,
                total_checked
            )

            writer.write(canvas)

            if fid == best:

                save_png(
                    OUT / "final_annotation_qa_dashboard.png",
                    canvas
                )

            print(
                f"[{n}/{len(frame_ids)}] {fid} | "
                f"{row['priority']} | "
                f"Review: {row['review_flags']}"
            )

    finally:

        writer.release()

    decoded = verify_video(video)

    require(
        decoded == len(frame_ids),
        "Final QA video verification failed"
    )

    issues.sort(
        key=lambda r: (
            r["priority"],
            r["frame_id"],
            r["step"],
            r["issue_code"]
        )
    )

    write_csv(
        OUT / "consolidated_annotation_issues.csv",
        issues,
        ISSUE_COLS
    )

    write_csv(
        OUT / "qa_module_results.csv",
        reports,
        list(reports[0])
    )

    write_csv(
        OUT / "qa_frame_review_queue.csv",
        queue,
        list(queue[0])
    )

    write_csv(
        OUT / "qa_manual_review_sample.csv",
        sample,
        list(queue[0]) + ["sample_reason"]
    )

    frame_queue = [
        r for r in queue
        if r["frame_id"] != "GLOBAL"
    ]

    counts = Counter(
        r["priority"]
        for r in frame_queue
    )

    issue_counts = Counter()

    for r in issues:

        issue_counts[
            f"{r['step']}:{r['issue_code']}"
        ] += r["occurrences"]

    status = (
        "INTEGRITY FAIL"
        if errors
        else "REVIEW PENDING"
        if reviews
        else "CHECKS PASSED"
    )

    summary = {
        "project": "RoadVision AI",
        "step": 62,
        "sequence": DRIVE.name,
        "processed_frames": len(frame_ids),
        "decoded_video_frames": decoded,
        "video_verified": True,
        "qa_modules_completed": len(reports),
        "schema_checked_records": total_checked,

        "schema_pass_fraction":
            summaries[58]["structural_pass_fraction"],

        "integrity_flags": errors,
        "review_flags": reviews,
        "consolidated_issue_rows": len(issues),

        "gis_line_review_pairs": sum(
            r["gis_line_review_pairs"]
            for r in queue
        ),

        "other_review_flags": sum(
            r["other_review_flags"]
            for r in queue
        ),

        "frames_with_flags": sum(
            r["priority"] != "P4"
            for r in frame_queue
        ),

        "frame_priority_counts": {
            p: counts[p]
            for p in ("P1", "P2", "P3", "P4")
        },

        "global_issue_occurrences": sum(
            r["integrity_flags"] + r["review_flags"]
            for r in queue
            if r["frame_id"] == "GLOBAL"
        ),

        "manual_review_sample_frames": len(sample),

        "integrity_checks_passed": errors == 0,

        "manual_review_pending": bool(issues),

        "qa_status": status,

        "dashboard_frame": best,

        "module_results": reports,

        "issue_counts": dict(issue_counts),

        "scope": (
            "Recorded-data structural and heuristic checks; "
            "not unique defects, annotation accuracy or driving validation"
        ),

        "processing_seconds": round(
            time.perf_counter() - started,
            2
        )
    }

    lines = [
        "ROADVISION AI - FINAL ANNOTATION QA REPORT",
        f"Sequence: {DRIVE.name}",
        f"Status: {status}",
        f"Processed frames: {len(frame_ids)}",
        f"Schema audit records: {total_checked:,}",
        f"Integrity flags: {errors:,}",
        f"Review flags: {reviews:,}",
        ""
    ]

    for r in reports:

        lines.append(
            f"Step {r['step']} {r['module']}: {r['status']} | "
            f"Integrity={r['integrity_flags']} | "
            f"Review={r['review_flags']}"
        )

    lines.extend([
        "",
        "Frame priorities:"
    ])

    lines.extend(
        f"{p}: {counts[p]}"
        for p in ("P1", "P2", "P3", "P4")
    )

    lines.extend([
        "",
        f"Manual review sample: {len(sample)} frames.",
        "P1: investigate integrity flags first.",
        "P2: review camera/temporal and other candidates.",
        "P3: inspect near-overlapping GIS line pairs.",
        "P4: no recorded flags; baseline review if available.",
        "Sample is a non-random, limited starting point.",
        "No annotations are automatically deleted or corrected.",
        "Counts can overlap between checks and are not unique defects.",
        "Structural integrity pass is not ground-truth accuracy."
    ])

    (OUT / "final_annotation_qa_report.txt").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    (OUT / "final_annotation_qa_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(
        "\n========== STEP 62 FINAL ANNOTATION QA SUMMARY =========="
    )

    for k, v in summary.items():

        print(f"{k}: {v}")

    print(f"Outputs saved: {OUT}")

    print("STEP 62 EXECUTION FINISHED")


if __name__ == "__main__":

    main()