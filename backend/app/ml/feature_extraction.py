from __future__ import annotations
import cv2
import numpy as np
from .preprocess import segment_leaf

FEATURE_NAMES = [f"hsv_{i}" for i in range(24)] + [f"rgb_{i}" for i in range(24)] + [f"lbp_{i}" for i in range(16)] + [f"hu_{i}" for i in range(7)] + ["aspect", "area_ratio", "perimeter_ratio", "circularity", "solidity", "margin_roughness", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "dominant_h", "dominant_s", "dominant_v"] + ["scene_green_ratio", "scene_purple_ratio", "scene_brown_ratio", "scene_upper_green", "scene_lower_green", "scene_vertical_spikes", "scene_purple_vertical_score", "scene_green_edge_density"]

def scene_signals(image: np.ndarray) -> dict[str, float]:
    """Signals that remain useful for full-plant and poster-style photos."""
    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = ((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] > 32) & (hsv[:, :, 2] > 28))
    purple = ((hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 175) & (hsv[:, :, 1] > 38) & (hsv[:, :, 2] > 35))
    brown = (((hsv[:, :, 0] <= 25) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] > 35) & (hsv[:, :, 2] < 210))
    contours, _ = cv2.findContours(purple.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vertical_spikes = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if cv2.contourArea(contour) > 10 and h > max(w * 1.35, 10): vertical_spikes += 1
    purple_vertical_score = float(purple.sum(axis=0).max() / 224)
    green_edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 70, 150)
    green_edge_density = float(np.logical_and(green_edges > 0, green).sum() / (green.sum() or 1))
    return {"green_ratio": float(green.mean()), "purple_ratio": float(purple.mean()), "brown_ratio": float(brown.mean()), "upper_green": float(green[:112].mean()), "lower_green": float(green[112:].mean()), "vertical_spikes": float(vertical_spikes), "purple_vertical_score": purple_vertical_score, "green_edge_density": green_edge_density}

def _hist(channel: np.ndarray, mask: np.ndarray, bins: int, max_value: int) -> np.ndarray:
    hist = cv2.calcHist([channel], [0], mask, [bins], [0, max_value]).flatten()
    total = hist.sum() or 1
    return hist / total

def _lbp(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    for i, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        code |= ((gray[1+dy:gray.shape[0]-1+dy, 1+dx:gray.shape[1]-1+dx] >= center).astype(np.uint8) << i)
    masked = mask[1:-1, 1:-1]
    hist = np.bincount((code // 16).flatten(), weights=(masked.flatten() > 0), minlength=16).astype(np.float32)
    return hist / (hist.sum() or 1)

def _glcm(gray: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    quant = (gray // 32).astype(np.uint8)
    valid = (mask[:, :-1] > 0) & (mask[:, 1:] > 0)
    a, b = quant[:, :-1][valid], quant[:, 1:][valid]
    glcm = np.zeros((8, 8), dtype=np.float64)
    for x, y in zip(a, b): glcm[x, y] += 1
    glcm /= glcm.sum() or 1
    i, j = np.indices(glcm.shape)
    contrast = float(((i-j) ** 2 * glcm).sum())
    homogeneity = float((glcm / (1 + np.abs(i-j))).sum())
    energy = float((glcm ** 2).sum())
    return contrast, homogeneity, energy

def extract_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    original = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    signals = scene_signals(original)
    image, mask = segment_leaf(original)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hists = np.concatenate([_hist(hsv[:, :, i], mask, 8, 180 if i == 0 else 256) for i in range(3)] + [_hist(rgb[:, :, i], mask, 8, 256) for i in range(3)])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else np.array([[[0,0]], [[1,1]], [[1,0]]], dtype=np.int32)
    area = max(cv2.contourArea(contour), 1.0); perimeter = max(cv2.arcLength(contour, True), 1.0)
    x, y, w, h = cv2.boundingRect(contour)
    hull_area = max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    # Edge-to-area ratio provides a simple serration/margin signal.
    edges = cv2.Canny(gray, 80, 160)
    margin = float(np.logical_and(edges > 0, mask > 0).sum() / area)
    glcm = _glcm(gray, mask)
    hsv_pixels = hsv[mask > 0]
    dominant = np.median(hsv_pixels, axis=0) / np.array([180, 255, 255]) if len(hsv_pixels) else np.zeros(3)
    scene_vector = np.array(list(signals.values()), dtype=np.float32)
    features = np.concatenate([hists[:24], hists[24:], _lbp(gray, mask), hu, [w/max(h,1), area/(224*224), perimeter/(224*4), 4*np.pi*area/(perimeter**2), area/hull_area, margin, *glcm, *dominant], scene_vector])
    return features.astype(np.float32), mask
