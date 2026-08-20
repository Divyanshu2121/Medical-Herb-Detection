from pathlib import Path
import cv2
import numpy as np

def make_heatmap(image: np.ndarray, mask: np.ndarray, destination: Path) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    focus = cv2.GaussianBlur((mask.astype(np.float32) / 255) * 0.75 + (edges > 0) * 0.25, (0, 0), 9)
    heat = cv2.applyColorMap(np.uint8(np.clip(focus, 0, 1) * 255), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(image, 0.58, heat, 0.42, 0)
    cv2.imwrite(str(destination), overlay)
    return destination.name
