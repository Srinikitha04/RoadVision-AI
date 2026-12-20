
import cv2
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parents[1]

# Read input image
image_path = root / "data" / "sample" / "synthetic_road.png"
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Input image not found")

# Grayscale conversion
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Noise reduction
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Edge detection
edges = cv2.Canny(blur, 50, 150)

# Output folder
output = root / "outputs"
output.mkdir(exist_ok=True)

# Save results
for name, result in [
    ("grayscale.png", gray),
    ("blurred.png", blur),
    ("edges.png", edges)
]:
    if not cv2.imwrite(str(output / name), result):
        raise RuntimeError("Image saving failed")

# Basic validation
assert gray.ndim == 2
assert np.count_nonzero(edges) > 0

print("Original shape:", image.shape)
print("Grayscale shape:", gray.shape)
print("Edge pixels:", np.count_nonzero(edges))
print("Preprocessing successful!")
