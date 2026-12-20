import cv2
import numpy as np

def enhance(img, condition):
    if condition == "low_brightness":
        return np.clip(255 * (img.astype(np.float32) / 255) ** 0.55, 0, 255).astype(np.uint8)
    if condition == "high_brightness":
        return np.clip(255 * (img.astype(np.float32) / 255) ** 1.5, 0, 255).astype(np.uint8)
    if condition == "gaussian_blur":
        blurred = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 2.0, blurred, -1.0, 0)
    if condition == "fog":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    if condition == "rain":
        return cv2.bilateralFilter(img, 9, 75, 75)
    if condition == "noise":
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    return img.copy()
