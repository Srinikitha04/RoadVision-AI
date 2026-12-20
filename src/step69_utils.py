import cv2
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
CONF_THRESHOLD=0.25
NMS_IOU=0.45
MATCH_IOU=0.50
IMAGE_SIZE=640
rng=np.random.default_rng(42)
model=YOLO(str(Path(__file__).resolve().parents[1]/"models"/"yolov8n.pt"))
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
