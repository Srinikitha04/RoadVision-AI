
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).resolve().parents[1]

# Load previous step outputs
folder = root / "outputs" / "real_road"

image = cv2.imread(str(folder / "original.png"))
edges = cv2.imread(
    str(folder / "edges.png"),
    cv2.IMREAD_GRAYSCALE
)

if image is None or edges is None:
    raise FileNotFoundError("Step 20 images not found")

height, width = edges.shape

# Create ROI polygon
vertices = np.array([[
    (int(width * 0.05), height - 1),
    (int(width * 0.40), int(height * 0.55)),
    (int(width * 0.60), int(height * 0.55)),
    (int(width * 0.95), height - 1)
]], dtype=np.int32)

# Create black mask
mask = np.zeros_like(edges)

# Fill selected region with white
cv2.fillPoly(mask, vertices, 255)

# Keep edges inside ROI
roi_edges = cv2.bitwise_and(edges, mask)

# Visualize ROI on original image
overlay = image.copy()
cv2.fillPoly(overlay, vertices, (0, 255, 0))

roi_preview = cv2.addWeighted(
    image, 0.7, overlay, 0.3, 0
)

# Save results
cv2.imwrite(str(folder / "roi_mask.png"), mask)
cv2.imwrite(str(folder / "roi_edges.png"), roi_edges)
cv2.imwrite(str(folder / "roi_preview.png"), roi_preview)

# Calculate edge reduction
before = np.count_nonzero(edges)
after = np.count_nonzero(roi_edges)

reduction = (1 - after / max(before, 1)) * 100

# Validate ROI
assert np.count_nonzero(roi_edges[mask == 0]) == 0
assert 0 < after <= before

print("Original edge pixels:", before)
print("ROI edge pixels:", after)
print(f"Edge reduction: {reduction:.2f}%")
print("ROI processing successful!")

# Display comparison
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Road")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(cv2.cvtColor(roi_preview, cv2.COLOR_BGR2RGB))
plt.title("Selected ROI")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(edges, cmap="gray")
plt.title("Before ROI")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(roi_edges, cmap="gray")
plt.title("After ROI")
plt.axis("off")

plt.tight_layout()
plt.savefig(folder / "roi_comparison.png", dpi=150)
plt.show()
