
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# Project root folder
root = Path(__file__).resolve().parents[1]
folder = root / "outputs" / "real_road"

# Load original road image
image = cv2.imread(str(folder / "original.png"))

# Load ROI edge image
edges = cv2.imread(
    str(folder / "roi_edges.png"),
    cv2.IMREAD_GRAYSCALE
)

# Validate input images
if image is None or edges is None:
    raise FileNotFoundError("Step 21 images not found")

if image.shape[:2] != edges.shape:
    raise ValueError("Image dimensions do not match")

start = time.perf_counter()

# Hough Transform
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=25,
    minLineLength=15,
    maxLineGap=20
)

# Create output images
line_image = np.zeros_like(image)
result = image.copy()

total_lines = 0
filtered_lines = 0

if lines is not None:

    # OpenCV array compatibility correction
    lines = np.asarray(lines).reshape(-1, 4)

    total_lines = len(lines)

    for line in lines:

        x1, y1, x2, y2 = map(int, line)

        dx = x2 - x1
        dy = y2 - y1

        # Ignore zero-length segments
        if dx == 0 and dy == 0:
            continue

        # Calculate line angle
        angle = abs(
            np.degrees(np.arctan2(dy, dx))
        )

        angle = min(angle, 180 - angle)

        # Remove nearly horizontal lines
        if angle < 15:
            continue

        filtered_lines += 1

        # Draw detected line segments
        cv2.line(
            line_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        # Draw lines on original road image
        cv2.line(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

# Calculate processing time
elapsed = (time.perf_counter() - start) * 1000

# Save output images
results = {
    "hough_lines.png": line_image,
    "hough_overlay.png": result
}

for name, output_image in results.items():

    if not cv2.imwrite(
        str(folder / name),
        output_image
    ):
        raise RuntimeError(f"Failed to save {name}")

# Basic validation
assert filtered_lines <= total_lines
assert result.shape == image.shape

# Display performance metrics
print("--------------------------------")
print("ROADVISION AI - HOUGH TRANSFORM")
print("--------------------------------")
print("Total detected lines:", total_lines)
print("Filtered lines:", filtered_lines)
print("Removed lines:", total_lines - filtered_lines)
print(f"Processing time: {elapsed:.2f} ms")

if filtered_lines == 0:
    print("Warning: No valid line candidates")
else:
    print("Hough Transform successful!")

print("--------------------------------")

# Display comparison
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Road")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(edges, cmap="gray")
plt.title("ROI Edges")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB))
plt.title("Detected Line Candidates")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Hough Transform Overlay")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    folder / "hough_comparison.png",
    dpi=150
)

plt.show()
