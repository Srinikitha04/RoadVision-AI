
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# Project root folder
root = Path(__file__).resolve().parents[1]

# KITTI training images
image_folder = (
    root / "data" / "kitti" / "data_road"
    / "training" / "image_2"
)

images = sorted(image_folder.glob("um_*.png"))

if not images:
    raise FileNotFoundError("KITTI images not found")

# Select first marked-road image
image_path = images[0]
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to read image")

start = time.perf_counter()

# Step 1: Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 2: Gaussian Blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Step 3: Canny Edge Detection
edges = cv2.Canny(blur, 50, 150)

elapsed = (time.perf_counter() - start) * 1000

# Save output images
output = root / "outputs" / "real_road"
output.mkdir(parents=True, exist_ok=True)

results = {
    "original.png": image,
    "grayscale.png": gray,
    "blurred.png": blur,
    "edges.png": edges
}

for name, result in results.items():
    if not cv2.imwrite(str(output / name), result):
        raise RuntimeError(f"Failed to save {name}")

# Basic validation
assert gray.shape == edges.shape
assert np.count_nonzero(edges) > 0

# Display results
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Road Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(blur, cmap="gray")
plt.title("Gaussian Blur")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.savefig(output / "comparison.png", dpi=150)

print("Image:", image_path.name)
print("Image shape:", image.shape)
print("Edge pixels:", np.count_nonzero(edges))
print(f"Processing time: {elapsed:.2f} ms")
print("Real road preprocessing successful!")

plt.show()
