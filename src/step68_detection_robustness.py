from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import json
import time
from ultralytics import YOLO


# ==========================================
# STEP 68 - DETECTION ROBUSTNESS EVALUATION
# RoadVision AI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolov8n.pt"

IMAGE_DIR = (
    ROOT / "data" / "kitti_raw" / "2011_09_26"
    / "2011_09_26_drive_0005_sync"
    / "image_02" / "data"
)

OUTPUT_DIR = ROOT / "outputs" / "detection_robustness"
ANNOTATED_DIR = OUTPUT_DIR / "images"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

for folder in [OUTPUT_DIR, ANNOTATED_DIR, COMPARISON_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

CONF_THRESHOLD = 0.25
NMS_IOU = 0.45
MATCH_IOU = 0.50
IMAGE_SIZE = 640

MAX_FRAMES = 154
RANDOM_SEED = 42

CONDITIONS = [
    "original",
    "low_brightness",
    "high_brightness",
    "gaussian_blur",
    "fog",
    "rain",
    "noise"
]

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================
# VALIDATE INPUTS
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(IMAGE_DIR)

image_files = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
])

if not image_files:
    raise RuntimeError("No camera images found.")

total_available = len(image_files)

indices = np.linspace(
    0,
    total_available - 1,
    min(MAX_FRAMES, total_available),
    dtype=int
)

selected_images = [image_files[i] for i in indices]

model = YOLO(str(MODEL_PATH))

print("\n========== STEP 68 STARTED ==========")
print("Model:", MODEL_PATH.name)
print("Available frames:", total_available)
print("Selected frames:", len(selected_images))
print("Conditions:", len(CONDITIONS))


# ==========================================
# ENVIRONMENT SIMULATIONS
# ==========================================

def apply_condition(image, condition):

    if condition == "original":
        return image.copy()

    if condition == "low_brightness":
        return np.clip(
            image.astype(np.float32) * 0.35,
            0, 255
        ).astype(np.uint8)

    if condition == "high_brightness":
        return np.clip(
            image.astype(np.float32) * 1.6 + 25,
            0, 255
        ).astype(np.uint8)

    if condition == "gaussian_blur":
        return cv2.GaussianBlur(image, (15, 15), 0)

    if condition == "fog":
        fog_layer = np.full_like(image, 230)

        return cv2.addWeighted(
            image, 0.55,
            fog_layer, 0.45,
            0
        )

    if condition == "rain":

        h, w = image.shape[:2]
        rain_layer = np.zeros_like(image)

        for _ in range(700):

            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))

            length = int(rng.integers(10, 30))

            cv2.line(
                rain_layer,
                (x, y),
                (x + 5, y + length),
                (180, 180, 180),
                1
            )

        rain_layer = cv2.GaussianBlur(
            rain_layer, (3, 3), 0
        )

        dark_image = (
            image.astype(np.float32) * 0.85
        ).astype(np.uint8)

        return cv2.addWeighted(
            dark_image, 1.0,
            rain_layer, 0.65,
            0
        )

    if condition == "noise":

        noise = rng.normal(
            0, 25, image.shape
        )

        return np.clip(
            image.astype(np.float32) + noise,
            0, 255
        ).astype(np.uint8)

    raise ValueError(f"Unknown condition: {condition}")


# ==========================================
# YOLO INFERENCE
# ==========================================

def detect_objects(image):

    start = time.perf_counter()

    result = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=NMS_IOU,
        imgsz=IMAGE_SIZE,
        verbose=False
    )[0]

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    detections = []

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, score, cls in zip(
            boxes, scores, classes
        ):

            detections.append({
                "box": box.tolist(),
                "confidence": float(score),
                "class_id": int(cls),
                "class_name": model.names[int(cls)]
            })

    return detections, result.plot(), inference_ms


# ==========================================
# INTERSECTION OVER UNION
# ==========================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        max(0, box_a[2] - box_a[0]) *
        max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0]) *
        max(0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ==========================================
# BASELINE DETECTION MATCHING
# ==========================================

def compare_detections(baseline, current):

    candidates = []

    for i, base in enumerate(baseline):

        for j, detected in enumerate(current):

            if base["class_id"] != detected["class_id"]:
                continue

            iou = calculate_iou(
                base["box"],
                detected["box"]
            )

            if iou >= MATCH_IOU:
                candidates.append((iou, i, j))

    candidates.sort(reverse=True)

    used_baseline = set()
    used_current = set()

    matched_ious = []
    confidence_changes = []

    for iou, i, j in candidates:

        if i in used_baseline or j in used_current:
            continue

        used_baseline.add(i)
        used_current.add(j)

        matched_ious.append(iou)

        confidence_changes.append(
            current[j]["confidence"]
            - baseline[i]["confidence"]
        )

    matched = len(used_baseline)

    return {
        "matched": matched,

        "missed_baseline": len(baseline) - matched,

        "unmatched_current": len(current) - matched,

        "retention_pct": (
            matched / len(baseline) * 100
            if baseline else np.nan
        ),

        "mean_matched_iou": (
            float(np.mean(matched_ious))
            if matched_ious else np.nan
        ),

        "mean_confidence_change": (
            float(np.mean(confidence_changes))
            if confidence_changes else np.nan
        )
    }


# ==========================================
# MAIN EVALUATION
# ==========================================

records = []
object_records = []

processed_frames = 0
saved_comparison = False

start_time = time.perf_counter()

for index, image_path in enumerate(selected_images):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Skipping unreadable image:", image_path)
        continue

    frame_id = image_path.stem

    baseline = None
    comparison_images = []

    for condition in CONDITIONS:

        modified = apply_condition(image, condition)

        detections, annotated, inference_ms = (
            detect_objects(modified)
        )

        if condition == "original":
            baseline = detections

        metrics = compare_detections(
            baseline, detections
        )

        mean_confidence = (
            float(np.mean([
                d["confidence"] for d in detections
            ]))
            if detections else np.nan
        )

        records.append({
            "frame_id": frame_id,
            "condition": condition,
            "baseline_count": len(baseline),
            "detection_count": len(detections),
            "mean_confidence": mean_confidence,
            "inference_ms": inference_ms,
            **metrics
        })

        for detection in detections:

            object_records.append({
                "frame_id": frame_id,
                "condition": condition,
                "class_id": detection["class_id"],
                "class_name": detection["class_name"],
                "confidence": detection["confidence"],
                "x1": detection["box"][0],
                "y1": detection["box"][1],
                "x2": detection["box"][2],
                "y2": detection["box"][3]
            })

        # Save annotated examples for first 3 frames
        if processed_frames < 3:

            cv2.imwrite(
                str(
                    ANNOTATED_DIR /
                    f"{frame_id}_{condition}.jpg"
                ),
                annotated
            )

        if not saved_comparison:

            comparison_images.append((
                condition,
                annotated,
                len(detections),
                metrics["retention_pct"]
            ))

    # Save side-by-side comparison
    if not saved_comparison:

        fig, axes = plt.subplots(
            4, 2, figsize=(18, 12)
        )

        axes = axes.flatten()

        for ax, item in zip(
            axes, comparison_images
        ):

            condition, annotated, count, retention = item

            ax.imshow(
                cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )
            )

            retention_text = (
                f"{retention:.1f}%"
                if np.isfinite(retention)
                else "N/A"
            )

            ax.set_title(
                f"{condition.replace('_', ' ').title()}\n"
                f"Objects: {count} | "
                f"Retention: {retention_text}"
            )

            ax.axis("off")

        for ax in axes[len(comparison_images):]:
            ax.axis("off")

        fig.suptitle(
            "RoadVision AI - Detection Robustness",
            fontsize=20,
            fontweight="bold"
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        plt.savefig(
            COMPARISON_DIR /
            "condition_comparison.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        saved_comparison = True

    processed_frames += 1

    print(
        f"[{index + 1}/{len(selected_images)}] "
        f"Frame {frame_id} completed"
    )


# ==========================================
# SAVE DETAILED METRICS
# ==========================================

if not records:
    raise RuntimeError("No frames processed.")

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_DIR / "robustness_metrics.csv",
    index=False
)

object_columns = [
    "frame_id", "condition", "class_id",
    "class_name", "confidence",
    "x1", "y1", "x2", "y2"
]

object_df = pd.DataFrame(
    object_records,
    columns=object_columns
)

object_df.to_csv(
    OUTPUT_DIR / "robustness_objects.csv",
    index=False
)


# ==========================================
# CONDITION-WISE SUMMARY
# ==========================================

summary = df.groupby(
    "condition", sort=False
).agg(
    frames=("frame_id", "count"),
    baseline_objects=("baseline_count", "sum"),
    total_detections=("detection_count", "sum"),
    matched_objects=("matched", "sum"),
    missed_baseline=("missed_baseline", "sum"),
    unmatched_current=("unmatched_current", "sum"),
    mean_frame_confidence=("mean_confidence", "mean"),
    mean_frame_iou=("mean_matched_iou", "mean"),
    mean_inference_ms=("inference_ms", "mean")
).reset_index()

summary["retention_pct"] = np.where(
    summary["baseline_objects"] > 0,
    summary["matched_objects"] /
    summary["baseline_objects"] * 100,
    np.nan
)

summary = summary.round(4)

summary.to_csv(
    OUTPUT_DIR / "robustness_condition_summary.csv",
    index=False
)


# ==========================================
# ROBUSTNESS DASHBOARD
# ==========================================

labels = [
    name.replace("_", " ").title()
    for name in summary["condition"]
]

fig, axes = plt.subplots(
    2, 3, figsize=(20, 10)
)

plots = [
    (
        "total_detections",
        "Total Detections",
        "#2563eb"
    ),
    (
        "retention_pct",
        "Baseline Retention (%)",
        "#16a34a"
    ),
    (
        "mean_frame_confidence",
        "Mean Frame Confidence",
        "#9333ea"
    ),
    (
        "missed_baseline",
        "Missed Baseline Detections",
        "#dc2626"
    ),
    (
        "mean_frame_iou",
        "Mean Matched IoU",
        "#0891b2"
    ),
    (
        "mean_inference_ms",
        "Mean Inference Time (ms)",
        "#ea580c"
    )
]

for ax, (column, title, color) in zip(
    axes.flatten(), plots
):

    values = summary[column].to_numpy(dtype=float)

    bars = ax.bar(
        labels,
        np.nan_to_num(values, nan=0),
        color=color
    )

    ax.set_title(title, fontweight="bold")

    ax.tick_params(
        axis="x",
        rotation=35
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    if column == "retention_pct":
        ax.set_ylim(0, 115)

    elif column in [
        "mean_frame_confidence",
        "mean_frame_iou"
    ]:
        ax.set_ylim(0, 1.15)

    for bar, value in zip(bars, values):

        label = (
            f"{value:.2f}"
            if np.isfinite(value)
            else "N/A"
        )

        ax.annotate(
            label,
            (
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),
            ha="center",
            va="bottom",
            fontsize=8
        )

fig.suptitle(
    "RoadVision AI | Step 68 Robustness Dashboard",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    OUTPUT_DIR / "robustness_dashboard.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# FINAL SUMMARY
# ==========================================

perturbed = summary[
    summary["condition"] != "original"
].dropna(subset=["retention_pct"])

best_condition = (
    perturbed.loc[
        perturbed["retention_pct"].idxmax(),
        "condition"
    ]
    if not perturbed.empty else None
)

worst_condition = (
    perturbed.loc[
        perturbed["retention_pct"].idxmin(),
        "condition"
    ]
    if not perturbed.empty else None
)

elapsed = round(
    time.perf_counter() - start_time, 2
)

report = {
    "project": "RoadVision AI",
    "step": 68,
    "model": MODEL_PATH.name,
    "sequence": "2011_09_26_drive_0005_sync",
    "available_frames": total_available,
    "selected_frames": len(selected_images),
    "processed_frames": processed_frames,
    "conditions_tested": len(CONDITIONS),
    "total_inference_runs": len(df),
    "confidence_threshold": CONF_THRESHOLD,
    "matching_iou_threshold": MATCH_IOU,
    "random_seed": RANDOM_SEED,
    "best_perturbed_condition": best_condition,
    "worst_perturbed_condition": worst_condition,
    "elapsed_seconds": elapsed,
    "condition_results": json.loads(
        summary.to_json(orient="records")
    ),
    "evaluation_type": (
        "Synthetic perturbation baseline consistency"
    ),
    "ground_truth_validation": False,
    "safety_validation": False
}

with open(
    OUTPUT_DIR / "robustness_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report, f,
        indent=4,
        allow_nan=False
    )


# ==========================================
# TEXT REPORT
# ==========================================

report_text = (
    "ROADVISION AI - STEP 68\n"
    "DETECTION ROBUSTNESS EVALUATION\n"
    "====================================\n\n"
    f"Model: {MODEL_PATH.name}\n"
    f"Processed frames: {processed_frames}\n"
    f"Conditions: {len(CONDITIONS)}\n"
    f"Inference runs: {len(df)}\n"
    f"Best perturbed condition: {best_condition}\n"
    f"Worst perturbed condition: {worst_condition}\n"
    f"Elapsed seconds: {elapsed}\n\n"
    "CONDITION RESULTS\n\n"
    + summary.to_string(index=False)
    + "\n\nLIMITATIONS\n"
    "Synthetic image perturbations only.\n"
    "Original predictions are the reference, "
    "not ground-truth annotations.\n"
    "Retention is not ground-truth recall.\n"
    "Unmatched detections are not confirmed false positives.\n"
    "Not a real-world autonomous driving safety validation.\n"
)

(OUTPUT_DIR / "robustness_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

print("\n========== STEP 68 ROBUSTNESS SUMMARY ==========")

for key, value in report.items():

    if key != "condition_results":
        print(f"{key}: {value}")

print("\n========== CONDITION RESULTS ==========")

print(summary.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTEP 68 COMPLETED SUCCESSFULLY")