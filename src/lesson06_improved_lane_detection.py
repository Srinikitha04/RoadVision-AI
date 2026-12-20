
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# ROADVISION AI
# Step 23 - Improved Lane Detection
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data/kitti/data_road/training/image_2"
GT_DIR = ROOT / "data/kitti/data_road/training/gt_image_2"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load KITTI road image
images = sorted(IMAGE_DIR.glob("um_*.png"))

if not images:
    raise FileNotFoundError("KITTI images not found")

image_path = images[0]
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load image")

start = time.perf_counter()

h, w = image.shape[:2]
center = w / 2

# 2. Image preprocessing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(blur, 50, 150)

# 3. White and yellow marking extraction
hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

white = cv2.inRange(
    hls,
    np.array([0, 175, 0]),
    np.array([180, 255, 110])
)

yellow = cv2.inRange(
    hls,
    np.array([15, 70, 90]),
    np.array([40, 255, 255])
)

color_mask = cv2.bitwise_or(white, yellow)

# 4. Region of Interest
roi = np.zeros_like(gray)

polygon = np.array([[
    (int(w * 0.08), h - 1),
    (int(w * 0.40), int(h * 0.55)),
    (int(w * 0.60), int(h * 0.55)),
    (int(w * 0.95), h - 1)
]], dtype=np.int32)

cv2.fillPoly(roi, polygon, 255)

markings = cv2.bitwise_and(color_mask, roi)

expanded = cv2.dilate(
    markings,
    np.ones((5, 5), np.uint8)
)

roi_edges = cv2.bitwise_and(edges, expanded)
roi_edges = cv2.bitwise_and(roi_edges, roi)

# 5. Hough line detection
lines = cv2.HoughLinesP(
    roi_edges,
    rho=1,
    theta=np.pi / 180,
    threshold=15,
    minLineLength=10,
    maxLineGap=35
)

left_candidates = []
right_candidates = []

candidate_image = image.copy()

bottom_y = h - 1
top_y = int(h * 0.60)

# 6. Filter lane candidates
if lines is not None:

    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):

        dx = float(x2 - x1)
        dy = float(y2 - y1)

        if abs(dy) < 6:
            continue

        length = np.hypot(dx, dy)

        if length < 12:
            continue

        # Supports nearly vertical markings
        a = dx / dy
        b = x1 - a * y1

        if abs(a) > 3:
            continue

        xb = a * bottom_y + b
        xt = a * top_y + b

        if not (0 <= xb < w and 0 <= xt < w):
            continue

        candidate = (a, b, length, xb)

        if xb < center:
            left_candidates.append(candidate)
        else:
            right_candidates.append(candidate)

        cv2.line(
            candidate_image,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 255),
            2
        )

# 7. Group nearby line segments
def estimate_boundaries(candidates):

    estimates = []

    for seed in candidates:

        nearby = [
            c for c in candidates
            if abs(c[3] - seed[3]) < w * 0.035
            and abs(c[0] - seed[0]) < 0.35
        ]

        weights = [c[2] for c in nearby]

        a = np.average(
            [c[0] for c in nearby],
            weights=weights
        )

        b = np.average(
            [c[1] for c in nearby],
            weights=weights
        )

        xb = int(a * bottom_y + b)
        xt = int(a * top_y + b)

        estimates.append({
            "bottom": (xb, bottom_y),
            "top": (xt, top_y),
            "support": sum(weights)
        })

    return estimates


left_estimates = estimate_boundaries(left_candidates)
right_estimates = estimate_boundaries(right_candidates)

# 8. Select geometrically plausible lane pair
best_pair = None
best_score = -np.inf

for left in left_estimates:

    for right in right_estimates:

        lb = left["bottom"][0]
        rb = right["bottom"][0]

        lt = left["top"][0]
        rt = right["top"][0]

        bottom_width = rb - lb
        top_width = rt - lt

        if not lb < center < rb:
            continue

        if not w * 0.12 < bottom_width < w * 0.70:
            continue

        if not 0 < top_width < bottom_width:
            continue

        if not all(0 <= x < w for x in [lb, rb, lt, rt]):
            continue

        lane_center = (lb + rb) / 2

        offset = abs(lane_center - center) / w

        support = (
            left["support"] + right["support"]
        ) / w

        # Heuristic ranking, not calibrated confidence
        score = (
            min(support, 3.0)
            - 2.0 * offset
            - bottom_width / w
        )

        if score > best_score:
            best_score = score
            best_pair = (left, right)

# 9. Generate lane region
result = image.copy()
lane_mask = np.zeros_like(gray)

if best_pair is not None:

    left, right = best_pair

    lane_polygon = np.array([[
        left["bottom"],
        left["top"],
        right["top"],
        right["bottom"]
    ]], dtype=np.int32)

    cv2.fillPoly(lane_mask, lane_polygon, 255)

    overlay = image.copy()

    cv2.fillPoly(
        overlay,
        lane_polygon,
        (0, 255, 0)
    )

    result = cv2.addWeighted(
        image, 0.70,
        overlay, 0.30,
        0
    )

    cv2.line(
        result,
        left["bottom"],
        left["top"],
        (255, 0, 0),
        4
    )

    cv2.line(
        result,
        right["bottom"],
        right["top"],
        (0, 0, 255),
        4
    )

    status = "Lane pair estimated"
    status_color = (0, 255, 0)

else:

    status = "Lane uncertain"
    status_color = (0, 165, 255)

cv2.putText(
    result,
    status,
    (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    status_color,
    2
)

elapsed = (time.perf_counter() - start) * 1000

# 10. KITTI ego-lane ground truth
gt_name = image_path.name.replace(
    "um_", "um_lane_", 1
)

gt_path = GT_DIR / gt_name

gt = cv2.imread(str(gt_path)) if gt_path.exists() else None

gt_display = np.zeros_like(gray)
comparison = image.copy()

iou = None
precision = None
recall = None
f1 = None

if gt is not None and gt.shape[:2] == (h, w):

    # KITTI labels:
    # Red channel identifies valid pixels.
    # Blue channel identifies positive lane pixels.
    valid = gt[:, :, 2] > 0

    actual = (gt[:, :, 0] > 0) & valid

    predicted = (lane_mask > 0) & valid

    gt_display[actual] = 255

    tp = np.count_nonzero(predicted & actual)
    fp = np.count_nonzero(predicted & ~actual & valid)
    fn = np.count_nonzero(~predicted & actual)

    def divide(a, b):
        return a / b if b > 0 else None

    iou = divide(tp, tp + fp + fn)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)

    # Green = correct prediction
    # Red = extra predicted region
    # Blue = missed actual lane region
    comparison[predicted & actual] = (0, 255, 0)
    comparison[predicted & ~actual & valid] = (0, 0, 255)
    comparison[~predicted & actual] = (255, 0, 0)

    comparison = cv2.addWeighted(
        image, 0.35,
        comparison, 0.65,
        0
    )

# 11. Save outputs
outputs = {
    "improved_color_mask.png": markings,
    "improved_roi_edges.png": roi_edges,
    "improved_lane_mask.png": lane_mask,
    "improved_lane_detection.png": result,
    "improved_ground_truth.png": gt_display,
    "improved_evaluation.png": comparison
}

for name, output in outputs.items():

    if not cv2.imwrite(str(OUTPUT_DIR / name), output):
        raise IOError(f"Unable to save {name}")

# 12. Performance report
print("\n========== ROADVISION AI ==========")
print("Image:", image_path.name)
print("Resolution:", w, "x", h)
print("Left candidates:", len(left_candidates))
print("Right candidates:", len(right_candidates))
print("Status:", status)
print("Processing time:", round(elapsed, 2), "ms")

def format_metric(value):

    if value is None:
        return "Not available"

    return f"{value * 100:.2f}%"

print("\n========== EVALUATION ==========")
print("Ground truth:", gt_name)
print("IoU:", format_metric(iou))
print("Precision:", format_metric(precision))
print("Recall:", format_metric(recall))
print("F1 Score:", format_metric(f1))

if gt is None or gt.shape[:2] != (h, w):
    print("Matching ground truth unavailable or invalid")

print("\nOutputs saved successfully")

# 13. Visualization
fig, axes = plt.subplots(2, 4, figsize=(18, 8))

panels = [
    (image, "Original Road"),
    (markings, "Lane Marking Mask"),
    (roi_edges, "Filtered ROI Edges"),
    (candidate_image, "Lane Candidates"),
    (lane_mask, "Predicted Lane"),
    (result, "Improved Lane Detection"),
    (gt_display, "KITTI Ground Truth" if iou is not None else "Ground Truth / IoU Unavailable"),
    (comparison, "Evaluation Overlay")
]

for ax, (img, title) in zip(axes.flat, panels):

    if img.ndim == 2:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    ax.set_title(title)
    ax.axis("off")

fig.suptitle(
    "RoadVision AI - Improved Lane Detection",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "improved_lane_comparison.png",
    dpi=150
)

plt.show()
