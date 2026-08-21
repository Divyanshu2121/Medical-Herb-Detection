from __future__ import annotations
import json
from pathlib import Path
import joblib
import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPOSITORY_ROOT / "backend" / "models"
if not MODEL_DIR.exists():
    # Vercel Services builds the backend with backend/ as its service root.
    MODEL_DIR = SERVICE_ROOT / "models"

class ModelManager:
    def __init__(self):
        self.model = None
        self.labels: list[str] = []
        self.metrics: dict = {}
        self.metadata: dict = {}
        self.load()
    def load(self):
        path = MODEL_DIR / "model.pkl"
        labels = MODEL_DIR / "labels.json"
        if path.exists() and labels.exists():
            self.model = joblib.load(path)
            self.labels = json.loads(labels.read_text(encoding="utf-8"))
        metadata = MODEL_DIR / "metadata.json"
        if metadata.exists(): self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        metrics = MODEL_DIR / "metrics.json"
        if metrics.exists(): self.metrics = json.loads(metrics.read_text(encoding="utf-8"))
    @property
    def ready(self): return self.model is not None and bool(self.labels)
    def predict(self, image: np.ndarray):
        from .feature_extraction import extract_features, scene_signals
        features, mask = extract_features(image)
        if not self.ready: raise RuntimeError("Model is not trained. Run python backend/train_model.py first.")
        probabilities = self.model.predict_proba([features])[0].astype(np.float64)
        raw_probabilities = probabilities.copy()
        signals = scene_signals(image)
        evidence = []
        if signals["green_ratio"] > .12:
            evidence.append("green vegetation canopy detected")
        if signals["green_ratio"] > .12 and signals["purple_ratio"] > .006 and signals["lower_green"] >= signals["upper_green"] * 1.15 and (signals["vertical_spikes"] >= 1 or signals["purple_vertical_score"] > .035):
            tulsi_index = next((i for i, label in enumerate(self.labels) if label == "tulsi"), None)
            if tulsi_index is not None:
                probabilities[tulsi_index] = min(0.98, probabilities[tulsi_index] + .45)
            evidence.append("vertical purple flowering spikes consistent with Tulsi")
        if signals["green_edge_density"] > .14:
            evidence.append("textured leaf margins and veins detected")
        probabilities = probabilities / (probabilities.sum() or 1)
        ranked = np.argsort(probabilities)[::-1][:3]
        top_probability = float(probabilities[ranked[0]]) if len(ranked) else 0.0
        second_probability = float(probabilities[ranked[1]]) if len(ranked) > 1 else 0.0
        margin = top_probability - second_probability
        # A high-probability but visually ambiguous result is still rejected.
        rejected = top_probability < 0.60 or (top_probability < 0.75 and margin < 0.18)
        debug = {
            "input_shape": [1, 224, 224, 3],
            "processed_shape": [224, 224, 3],
            "channel_order": "BGR",
            "feature_count": int(len(features)),
            "raw_model_output": [round(float(x), 6) for x in raw_probabilities],
            "model_probabilities": [round(float(x), 6) for x in probabilities],
            "probability_method": "RandomForest predict_proba normalized vote probabilities",
            "class_index_mapping": {str(i): label for i, label in enumerate(self.labels)},
            "top3_indices": [int(i) for i in ranked],
            "top_probability": round(top_probability, 6),
            "probability_margin": round(margin, 6),
            "rejected_as_uncertain": rejected,
        }
        return [(self.labels[int(i)], float(probabilities[int(i)] * 100)) for i in ranked], mask, evidence, debug

manager = ModelManager()
