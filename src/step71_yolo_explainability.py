
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolov8n.pt"

OUT = ROOT / "outputs" / "explainable_ai" / "yolo"
OUT.mkdir(parents=True, exist_ok=True)

GRID_ROWS = 6
GRID_COLS = 12
BATCH_SIZE = 4
CONF_THRESHOLD = 0.25
MATCH_IOU = 0.30
TARGET_CLASSES = ["car", "person", "bicycle"]

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
args = parser.parse_args()

IMAGE_PATH = Path(args.image)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

start_time = time.perf_counter()

print("\nSTEP 71.3 YOLO EXPLAINABILITY STARTED")
print("Input:", IMAGE_PATH)
print("Device: CPU")

model = YOLO(str(MODEL_PATH))

height, width = image.shape[:2]


def predict(images):
    return model.predict(
        source=images,
        device="cpu",
        imgsz=640,
        conf=CONF_THRESHOLD,
        verbose=False
    )


def extract_detections(result):
    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:
        class_id = int(box.cls.item())

        detections.append({
            "class_id": class_id,
            "class_name": model.names[class_id],
            "confidence": float(box.conf.item()),
            "bbox": box.xyxy[0].cpu().numpy()
        })

    return detections


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return float(intersection / union) if union > 0 else 0.0


def match_detection(target, detections):
    candidates = []

    for det in detections:
        if det["class_id"] != target["class_id"]:
            continue

        overlap = iou(
            target["bbox"],
            det["bbox"]
        )

        if overlap >= MATCH_IOU:
            candidates.append((overlap, det))

    if not candidates:
        return 0.0, 0.0, False

    overlap, best = max(
        candidates,
        key=lambda x: (x[0], x[1]["confidence"])
    )

    return best["confidence"], overlap, True


baseline_result = predict([image])[0]
baseline = extract_detections(baseline_result)

targets = []

for class_name in TARGET_CLASSES:
    candidates = [
        d for d in baseline
        if d["class_name"] == class_name
    ]

    if candidates:
        targets.append(
            max(candidates, key=lambda d: d["confidence"])
        )

if not targets:
    raise RuntimeError(
        "No car, person or bicycle detected. "
        "Select another raw camera frame."
    )

print("Baseline detections:", len(baseline))
print("Selected targets:", len(targets))

for target in targets:
    print(
        target["class_name"],
        round(target["confidence"], 4)
    )

row_edges = np.linspace(
    0, height, GRID_ROWS + 1, dtype=int
)

col_edges = np.linspace(
    0, width, GRID_COLS + 1, dtype=int
)

regions = []

for r in range(GRID_ROWS):
    for c in range(GRID_COLS):
        regions.append((
            r,
            c,
            col_edges[c],
            row_edges[r],
            col_edges[c + 1],
            row_edges[r + 1]
        ))

heatmaps = {
    t["class_name"]: np.zeros(
        (GRID_ROWS, GRID_COLS),
        dtype=np.float32
    )
    for t in targets
}

records = []

fill_color = tuple(
    int(v) for v in image.mean(axis=(0, 1))
)

for offset in range(0, len(regions), BATCH_SIZE):

    batch_regions = regions[
        offset:offset + BATCH_SIZE
    ]

    batch_images = []

    for r, c, x1, y1, x2, y2 in batch_regions:

        masked = image.copy()

        masked[y1:y2, x1:x2] = fill_color

        batch_images.append(masked)

    results = predict(batch_images)

    for region, result in zip(batch_regions, results):

        r, c, x1, y1, x2, y2 = region

        detections = extract_detections(result)

        for target in targets:

            name = target["class_name"]

            confidence, overlap, matched = match_detection(
                target,
                detections
            )

            drop = target["confidence"] - confidence

            heatmaps[name][r, c] = max(0.0, drop)

            records.append({
                "target_class": name,
                "grid_row": r,
                "grid_col": c,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "baseline_confidence": target["confidence"],
                "occluded_confidence": confidence,
                "confidence_drop": drop,
                "matched_iou": overlap,
                "matched": matched
            })

    print(
        f"[{min(offset + BATCH_SIZE, len(regions))}"
        f"/{len(regions)}] Regions evaluated"
    )


df = pd.DataFrame(records)

df.to_csv(
    OUT / "occlusion_metrics.csv",
    index=False
)

summaries = []

for target in targets:

    name = target["class_name"]

    heatmap = heatmaps[name]

    max_drop = float(heatmap.max())

    resized = cv2.resize(
        heatmap,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    # Fixed confidence-drop scale from 0 to 1.
    normalized = np.clip(resized, 0, 1)

    colored = cv2.applyColorMap(
        np.uint8(normalized * 255),
        cv2.COLORMAP_JET
    )

    alpha = (normalized * 0.85)[..., None]

    overlay = (
        image.astype(float) * (1 - alpha)
        + colored.astype(float) * alpha
    ).astype(np.uint8)

    x1, y1, x2, y2 = (
        target["bbox"].astype(int)
    )

    annotated = image.copy()

    for canvas in [annotated, overlay]:
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        cv2.putText(
            canvas,
            f"{name} {target['confidence']:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    cv2.imwrite(
        str(OUT / f"{name}_overlay.jpg"),
        overlay
    )

    np.save(
        OUT / f"{name}_heatmap.npy",
        heatmap
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(15, 10),
        constrained_layout=True
    )

    fig.patch.set_facecolor("#101827")

    fig.suptitle(
        f"ROADVISION AI | {name.upper()} EXPLAINABILITY",
        color="white",
        fontsize=17,
        fontweight="bold"
    )

    axes[0].imshow(
        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    )

    axes[0].set_title(
        "Original target detection",
        color="white"
    )

    hm = axes[1].imshow(
        heatmap,
        cmap="inferno",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    axes[1].set_title(
        "Occlusion confidence-drop map",
        color="white"
    )

    colorbar = fig.colorbar(
        hm,
        ax=axes[1],
        fraction=0.025
    )

    colorbar.ax.tick_params(colors="white")

    axes[2].imshow(
        cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    )

    axes[2].set_title(
        f"Explanation overlay | Max drop: {max_drop:.3f}",
        color="white"
    )

    for ax in axes:
        ax.axis("off")

    fig.savefig(
        OUT / f"{name}_explanation.png",
        dpi=180,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    subset = df[df["target_class"] == name]

    summaries.append({
        "target_class": name,
        "baseline_confidence": target["confidence"],
        "maximum_confidence_drop": max_drop,
        "mean_positive_drop": float(
            subset["confidence_drop"].clip(lower=0).mean()
        ),
        "missing_matches": int(
            (~subset["matched"]).sum()
        ),
        "regions_evaluated": len(regions)
    })

    print(name, "explanation generated")


summary_df = pd.DataFrame(summaries)

summary_df.to_csv(
    OUT / "object_explanation_summary.csv",
    index=False
)

expected_records = len(targets) * len(regions)

assert len(df) == expected_records

assert np.isfinite(
    df["confidence_drop"]
).all()

summary = {
    "project": "RoadVision AI",
    "step": "71.3",
    "method": "Occlusion Sensitivity",
    "model": "YOLOv8n",
    "device": "CPU",
    "source_image": str(IMAGE_PATH),
    "baseline_detections": len(baseline),
    "explained_objects": len(targets),
    "grid_rows": GRID_ROWS,
    "grid_cols": GRID_COLS,
    "occluded_images": len(regions),
    "inference_images": len(regions) + 1,
    "explanation_records": len(df),
    "confidence_threshold": CONF_THRESHOLD,
    "matching_iou_threshold": MATCH_IOU,
    "elapsed_seconds": round(
        time.perf_counter() - start_time, 2
    ),
    "verification_passed": True,
    "causal_validation": False,
    "ground_truth_validation": False,
    "safety_validation": False,
    "objects": summaries
}

with open(
    OUT / "yolo_xai_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n========== STEP 71.3 SUMMARY ==========")

print(summary_df.to_string(index=False))

print("\nInference images:", len(regions) + 1)
print("Explanation records:", len(df))
print("Elapsed seconds:", summary["elapsed_seconds"])
print("Verification checks passed")
print("Output:", OUT)
print("STEP 71.3 COMPLETED SUCCESSFULLY")
