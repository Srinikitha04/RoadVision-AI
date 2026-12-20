
import cv2
import numpy as np
from pathlib import Path

# Project location
root = Path(__file__).resolve().parents[1]

# Create a black image
image = np.zeros((480, 640, 3), dtype=np.uint8)

# Draw left road boundary
cv2.line(image, (80, 479), (280, 200),
         (255, 255, 255), 8)

# Draw right road boundary
cv2.line(image, (560, 479), (360, 200),
         (255, 255, 255), 8)

# Save image
path = root / "data" / "sample" / "synthetic_road.png"

if not cv2.imwrite(str(path), image):
    raise RuntimeError("Image saving failed")

print("RoadVision AI")
print("Image shape:", image.shape)
print("Image created successfully!")
print("Saved at:", path)
