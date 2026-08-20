from __future__ import annotations
import cv2
import numpy as np

def assess_image(image: np.ndarray) -> dict:
    """Reject unusable uploads before the classifier can force a class."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    saturation_ratio = float((hsv[:, :, 1] > 32).mean())
    green_ratio = float(((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] > 32) & (hsv[:, :, 2] > 28)).mean())
    edge_ratio = float((cv2.Canny(gray, 60, 140) > 0).mean())
    reasons = []
    if min(height, width) < 96:
        reasons.append("the image is too small")
    if blur_score < 8:
        reasons.append("the image is too blurry")
    if brightness < 18 or brightness > 249:
        reasons.append("the lighting is too dark or overexposed")
    if saturation_ratio < 0.025 and green_ratio < 0.008 and edge_ratio < 0.012:
        reasons.append("no clear leaf or plant foreground was detected")
    ok = not reasons
    return {
        "ok": ok,
        "status": "ok" if ok else "low_quality",
        "message": "Image quality is sufficient for analysis." if ok else "The image quality is insufficient for reliable identification. Please upload a clear image of a single leaf or plant.",
        "reasons": reasons,
        "original_dimensions": [int(width), int(height)],
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "saturation_ratio": round(saturation_ratio, 4),
        "green_ratio": round(green_ratio, 4),
    }

def segment_leaf(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized BGR image and a robust foreground mask."""
    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Green/brown leaves are both supported; saturation and contrast isolate the subject.
    sat = hsv[:, :, 1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = ((sat > 28) & (gray < 245)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 500:
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)
    if cv2.countNonZero(mask) < 500:
        mask = np.full((224, 224), 255, np.uint8)
    return image, mask
