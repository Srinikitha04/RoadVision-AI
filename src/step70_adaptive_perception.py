from pathlib import Path
import time
import json

import cv2
import numpy as np
import pandas as pd
import joblib

from ultralytics import YOLO

from step70_condition_classifier import extract_features
from step69_utils import apply_condition
from step69_enhancement import enhance


ROOT = Path(__file__).resolve().parents[1]

DATA = (
    ROOT / "data/kitti_raw/2011_09_26"
    / "2011_09_26_drive_0005_sync"
    / "image_02/data"
)

OUT = ROOT / "outputs/adaptive_perception"

IMAGES = OUT / "images"
COMPARISONS = OUT / "comparisons"

IMAGES.mkdir(parents=True, exist_ok=True)
COMPARISONS.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "original",
    "low_brightness",
    "high_brightness",
    "gaussian_blur",
    "fog",
    "rain",
    "noise"
]

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
CLASSIFIER_THRESHOLD = 0.80

ENHANCEMENT_POLICY = {
    "original": "bypass",
    "low_brightness": "gamma_correction",
    "high_brightness": "bypass",
    "gaussian_blur": "sharpening",
    "fog": "clahe",
    "rain": "bypass",
    "noise": "bypass"
}


# ==========================================
# LOAD MODELS
# ==========================================

bundle = joblib.load(
    ROOT / "models/environment_classifier.joblib"
)

classifier = bundle["model"]
feature_columns = bundle["feature_columns"]

detector = YOLO(
    str(ROOT / "models/yolov8n.pt")
)


# ==========================================
# AUTOMATIC CONDITION PREDICTION
# ==========================================

def predict_condition(image):

    features = extract_features(image)

    X = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    probabilities = classifier.predict_proba(X)[0]

    index = int(np.argmax(probabilities))

    condition = str(classifier.classes_[index])

    confidence = float(probabilities[index])

    return condition, confidence


# ==========================================
# ADAPTIVE ENHANCEMENT
# ==========================================

def adaptive_preprocess(image):

    start = time.perf_counter()

    condition, confidence = predict_condition(image)

    action = ENHANCEMENT_POLICY[condition]

    if confidence < CLASSIFIER_THRESHOLD:
        action = "uncertain_bypass"

    if action in ["bypass", "uncertain_bypass"]:

        processed = image.copy()

    else:

        processed = enhance(image, condition)

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    return (
        processed,
        condition,
        confidence,
        action,
        elapsed_ms
    )


# ==========================================
# OBJECT DETECTION
# ==========================================

def detect(image):

    start = time.perf_counter()

    result = detector.predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )[0]

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    boxes = result.boxes.xyxy.cpu().numpy()

    classes = (
        result.boxes.cls.cpu().numpy().astype(int)
    )

    confidences = result.boxes.conf.cpu().numpy()

    return {
        "boxes": boxes,
        "classes": classes,
        "confidences": confidences,
        "count": len(boxes),
        "image": result.plot(),
        "inference_ms": elapsed_ms
    }


# ==========================================
# BOUNDING BOX IOU
# ==========================================

def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return float(
        intersection / union
    ) if union > 0 else 0.0


# ==========================================
# CLASS-AWARE ONE-TO-ONE MATCHING
# ==========================================

def match_detections(baseline, current):

    candidates = []

    for i, box_a in enumerate(baseline["boxes"]):

        for j, box_b in enumerate(current["boxes"]):

            if baseline["classes"][i] != current["classes"][j]:
                continue

            iou = calculate_iou(box_a, box_b)

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, i, j))

    candidates.sort(reverse=True)

    used_a = set()
    used_b = set()

    matched_ious = []

    for iou, i, j in candidates:

        if i in used_a or j in used_b:
            continue

        used_a.add(i)
        used_b.add(j)

        matched_ious.append(iou)

    return len(used_a), (
        float(np.mean(matched_ious))
        if matched_ious else 0.0
    )


# ==========================================
# VISUAL LABEL
# ==========================================

def add_label(image, text):

    output = cv2.copyMakeBorder(
        image,
        42, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 25, 35)
    )

    cv2.putText(
        output,
        text,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return output


# ==========================================
# MAIN EVALUATION
# ==========================================

def main():

    start_time = time.perf_counter()

    # Evaluate only held-out classifier frames.

    test_predictions = pd.read_csv(
        OUT / "condition_predictions.csv",
        dtype={"frame_id": str}
    )

    test_frames = {
        int(x)
        for x in test_predictions["frame_id"]
    }

    files = sorted(
        p for p in DATA.iterdir()
        if p.suffix.lower() in [
            ".png", ".jpg", ".jpeg"
        ]
        and int(p.stem) in test_frames
    )

    assert len(files) == len(test_frames) == 40

    records = []
    inference_runs = 0

    print("\nSTEP 70.2 ADAPTIVE PERCEPTION STARTED")
    print("Held-out frames:", len(files))

    for index, path in enumerate(files):

        original = cv2.imread(str(path))

        if original is None:
            raise RuntimeError(str(path))

        baseline = detect(original)

        inference_runs += 1

        for condition in CONDITIONS:

            degraded = apply_condition(
                original.copy(), condition
            )

            (
                processed,
                predicted,
                confidence,
                action,
                preprocessing_ms
            ) = adaptive_preprocess(degraded)

            before = detect(degraded)

            inference_runs += 1

            if action in [
                "bypass",
                "uncertain_bypass"
            ]:

                after = before
                additional_inference_ms = 0.0

            else:

                after = detect(processed)

                inference_runs += 1

                additional_inference_ms = (
                    after["inference_ms"]
                )

            before_matched, before_iou = (
                match_detections(baseline, before)
            )

            after_matched, after_iou = (
                match_detections(baseline, after)
            )

            records.append({
                "frame_id": path.stem,
                "actual_condition": condition,
                "predicted_condition": predicted,
                "classification_confidence": confidence,
                "classification_correct": (
                    condition == predicted
                ),
                "action": action,
                "baseline_objects": baseline["count"],
                "before_detections": before["count"],
                "after_detections": after["count"],
                "before_matched": before_matched,
                "after_matched": after_matched,
                "net_gain": (
                    after_matched - before_matched
                ),
                "before_iou": before_iou,
                "after_iou": after_iou,
                "preprocessing_ms": preprocessing_ms,
                "before_inference_ms": before["inference_ms"],
                "additional_inference_ms": additional_inference_ms,
                "adaptive_pipeline_ms": (
                    preprocessing_ms + after["inference_ms"]
                )
            })

            # Save representative visual comparisons.

            if index == 0:

                first = add_label(
                    baseline["image"],
                    "Original baseline"
                )

                second = add_label(
                    before["image"],
                    f"Input condition: {condition}"
                )

                third = add_label(
                    after["image"],
                    f"Predicted: {predicted} | "
                    f"Action: {action}"
                )

                comparison = np.vstack([
                    first,
                    second,
                    third
                ])

                cv2.imwrite(
                    str(COMPARISONS / f"{condition}.jpg"),
                    comparison
                )

                cv2.imwrite(
                    str(IMAGES / f"{condition}_adaptive.jpg"),
                    after["image"]
                )

        print(
            f"[{index + 1}/{len(files)}] "
            f"Frame {path.stem} completed",
            flush=True
        )

    df = pd.DataFrame(records)

    df.to_csv(
        OUT / "adaptive_metrics.csv",
        index=False
    )

    # ======================================
    # CONDITION-WISE SUMMARY
    # ======================================

    summary = df.groupby(
        "actual_condition",
        sort=False
    ).agg(
        frames=("frame_id", "count"),
        baseline=("baseline_objects", "sum"),
        before_matched=("before_matched", "sum"),
        after_matched=("after_matched", "sum"),
        net_gain=("net_gain", "sum"),
        classifier_accuracy=(
            "classification_correct", "mean"
        ),
        mean_preprocessing_ms=(
            "preprocessing_ms", "mean"
        ),
        mean_pipeline_ms=(
            "adaptive_pipeline_ms", "mean"
        )
    ).reset_index()

    denominator = summary["baseline"].replace(
        0, np.nan
    )

    summary["before_retention_pct"] = (
        summary["before_matched"]
        / denominator * 100
    )

    summary["after_retention_pct"] = (
        summary["after_matched"]
        / denominator * 100
    )

    summary["improvement_pp"] = (
        summary["after_retention_pct"]
        - summary["before_retention_pct"]
    )

    summary["classifier_accuracy"] *= 100

    summary.to_csv(
        OUT / "adaptive_condition_summary.csv",
        index=False
    )

    actions = pd.crosstab(
        df["actual_condition"],
        df["action"]
    )

    actions.to_csv(
        OUT / "adaptive_action_summary.csv"
    )

    final = {
        "project": "RoadVision AI",
        "step": "70.2",
        "evaluated_frames": len(files),
        "conditions": len(CONDITIONS),
        "evaluations": len(df),
        "inference_runs": inference_runs,
        "classifier_accuracy_pct": float(
            df["classification_correct"].mean() * 100
        ),
        "enhancement_applied": int(
            (~df["action"].isin([
                "bypass",
                "uncertain_bypass"
            ])).sum()
        ),
        "enhancement_bypassed": int(
            df["action"].isin([
                "bypass",
                "uncertain_bypass"
            ]).sum()
        ),
        "net_additional_matches": int(
            df["net_gain"].sum()
        ),
        "mean_preprocessing_ms": float(
            df["preprocessing_ms"].mean()
        ),
        "mean_pipeline_ms": float(
            df["adaptive_pipeline_ms"].mean()
        ),
        "elapsed_seconds": round(
            time.perf_counter() - start_time, 2
        ),
        "held_out_classifier_frames": True,
        "independent_policy_validation": False,
        "ground_truth_validation": False,
        "real_weather_validation": False,
        "safety_validation": False
    }

    (OUT / "adaptive_summary.json").write_text(
        json.dumps(final, indent=4),
        encoding="utf-8"
    )

    report = summary.round(4).to_string(
        index=False
    )

    (OUT / "adaptive_report.txt").write_text(
        report + "\n\n" + actions.to_string(),
        encoding="utf-8"
    )

    print("\n========== STEP 70.2 SUMMARY ==========")

    for key, value in final.items():
        print(f"{key}: {value}")

    print("\n========== CONDITION RESULTS ==========")
    print(report)

    print("\n========== ACTION SUMMARY ==========")
    print(actions)

    print("\nSTEP 70.2 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()