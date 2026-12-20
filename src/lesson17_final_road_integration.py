import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

# ==========================================
# ROADVISION AI
# Step 32 - Final Road Module Integration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = ROOT / "outputs"

FINAL_DIR = OUTPUTS / "final_road_module"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

# 1. Required module outputs

files = {
    "Original Road":
        "road_segmentation/original_road.png",

    "Lane Detection":
        "integrated_perception/lane_detection.png",

    "YOLO Object Detection":
        "object_detection/yolo_object_detection.png",

    "Integrated Perception":
        "integrated_perception/integrated_perception.png",

    "Road Segmentation":
        "road_segmentation/road_segmentation_overlay.png",

    "Road Boundary Extraction":
        "road_boundaries/combined_road_geometry.png",

    "Drivable Area Estimate":
        "drivable_area/drivable_area_overlay.png",

    "KITTI Ground Truth":
        "road_evaluation/ground_truth_overlay.png",

    "Segmentation Error Map":
        "road_evaluation/pixel_error_map.png"
}

images = {}

# 2. Validate and load outputs

print("Validating previous module outputs...")

for title, relative_path in files.items():

    path = OUTPUTS / relative_path

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(
            f"Missing output: {path}"
        )

    images[title] = image

    print(f"[OK] {title}")

original = images["Original Road"]
h, w = original.shape[:2]

for title, image in images.items():

    if image.shape[:2] != (h, w):
        raise ValueError(
            f"Resolution mismatch: {title}"
        )

# 3. Load actual evaluation metrics

metrics_path = (
    OUTPUTS /
    "road_evaluation/road_metrics.csv"
)

metrics_df = pd.read_csv(metrics_path)

refined = metrics_df[
    metrics_df["Method"] == "Refined Road Mask"
].iloc[0]

raw = metrics_df[
    metrics_df["Method"] == "GrabCut"
].iloc[0]

# 4. Load object detection results

objects_path = (
    OUTPUTS /
    "object_detection/object_detections.csv"
)

objects_df = pd.read_csv(objects_path)

total_objects = len(objects_df)

# 5. Load road geometry

geometry_path = (
    OUTPUTS /
    "road_boundaries/road_geometry.csv"
)

geometry_df = pd.read_csv(geometry_path)

# 6. Calculate road and candidate coverage

road_mask = cv2.imread(
    str(
        OUTPUTS /
        "road_segmentation/road_mask.png"
    ),
    cv2.IMREAD_GRAYSCALE
)

candidate_mask = cv2.imread(
    str(
        OUTPUTS /
        "drivable_area/candidate_area_mask.png"
    ),
    cv2.IMREAD_GRAYSCALE
)

for mask in [road_mask, candidate_mask]:

    if mask is None:
        raise FileNotFoundError(
            "Required road mask is missing."
        )

    if mask.shape != (h, w):
        raise ValueError(
            "Mask resolution mismatch."
        )

road_coverage = (
    np.count_nonzero(road_mask > 127)
    / road_mask.size * 100
)

candidate_coverage = (
    np.count_nonzero(candidate_mask > 127)
    / candidate_mask.size * 100
)

iou_change = float(
    refined["IoU"] - raw["IoU"]
)

# 7. Consolidated project report

report = {
    "project": "RoadVision AI",
    "module": "Camera-Based Road Perception",
    "step": 32,
    "image": "um_000000.png",
    "resolution": f"{w} x {h}",
    "status": "Module outputs integrated",

    "total_object_detections": total_objects,
    "road_geometry_samples": len(geometry_df),

    "road_image_coverage_percent":
        round(float(road_coverage), 2),

    "candidate_area_coverage_percent":
        round(float(candidate_coverage), 2),

    "segmentation_metrics": {
        "iou_percent":
            round(float(refined["IoU"]), 2),

        "precision_percent":
            round(float(refined["Precision"]), 2),

        "recall_percent":
            round(float(refined["Recall"]), 2),

        "f1_percent":
            round(float(refined["F1 Score"]), 2),

        "pixel_accuracy_percent":
            round(float(refined["Pixel Accuracy"]), 2),

        "iou_improvement_pp":
            round(iou_change, 2)
    },

    "evaluation_scope":
        "One development image",

    "limitations": [
        "Saved outputs are integrated.",
        "Independent validation is pending.",
        "Road boundaries are image-based estimates.",
        "Road coverage is not accuracy.",
        "Object confidence is not accuracy.",
        "Physical distance is not estimated.",
        "Not suitable for actual driving decisions."
    ]
}

# 8. Save JSON report

with open(
    FINAL_DIR / "road_module_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

# 9. Save consolidated CSV metrics

metrics_df.to_csv(
    FINAL_DIR / "final_road_metrics.csv",
    index=False
)

# 10. Generate final dashboard

fig, axes = plt.subplots(
    3, 3,
    figsize=(20, 12)
)

for ax, (title, image) in zip(
    axes.flat,
    images.items()
):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    ax.imshow(rgb)
    ax.set_title(title, fontsize=12)
    ax.axis("off")

fig.suptitle(
    "RoadVision AI - Final Road Perception Module",
    fontsize=22,
    fontweight="bold"
)

footer = (
    f"Objects: {total_objects} | "
    f"IoU: {refined['IoU']:.2f}% | "
    f"Precision: {refined['Precision']:.2f}% | "
    f"Recall: {refined['Recall']:.2f}% | "
    f"F1: {refined['F1 Score']:.2f}% | "
    f"Pixel Accuracy: "
    f"{refined['Pixel Accuracy']:.2f}%"
)

fig.text(
    0.5, 0.045,
    footer,
    ha="center",
    fontsize=12,
    fontweight="bold"
)

fig.text(
    0.5, 0.018,
    "Single development image | "
    "Research prototype only",
    ha="center",
    fontsize=10
)

plt.tight_layout(
    rect=[0, 0.07, 1, 0.94]
)

fig.savefig(
    FINAL_DIR / "final_road_dashboard.png",
    dpi=150,
    bbox_inches="tight"
)

# 11. Generate terminal summary

summary = f"""
========== ROADVISION AI ==========
Step 32 - Final Road Module Integration

Image: um_000000.png
Resolution: {w} x {h}

========== MODULE STATUS ==========
Lane Detection: Integrated
YOLO Object Detection: Integrated
Road Segmentation: Integrated
Road Boundary Extraction: Integrated
Drivable Area Estimation: Integrated
Ground Truth Evaluation: Integrated

========== ROAD ANALYSIS ==========
Total object detections: {total_objects}
Road geometry samples: {len(geometry_df)}
Road coverage: {road_coverage:.2f}%
Candidate area coverage: {candidate_coverage:.2f}%

========== EVALUATION ==========
IoU: {refined['IoU']:.2f}%
Precision: {refined['Precision']:.2f}%
Recall: {refined['Recall']:.2f}%
F1 Score: {refined['F1 Score']:.2f}%
Pixel Accuracy: {refined['Pixel Accuracy']:.2f}%
IoU improvement: {iou_change:+.2f} pp

========== LIMITATIONS ==========
Integration uses saved module outputs.
Metrics represent one development image.
Independent dataset validation is pending.
Physical road distances are not estimated.
Research prototype only.

========== PROJECT PROGRESS ==========
Completed milestone target: 32/80
Numbered milestone progress: 40%

Next module:
LiDAR and 3D Point Cloud Processing
Steps 33-40

All final road module outputs saved.
"""

print(summary)

(FINAL_DIR / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

print(f"Output folder: {FINAL_DIR}")

plt.show()