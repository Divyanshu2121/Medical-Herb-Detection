"""Verify that the saved demo images resolve to their own dataset labels."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.ml.model_loader import ModelManager

def main() -> int:
    manager = ModelManager()
    rows = []
    for path in sorted((ROOT / "data" / "samples").glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        predictions, _mask, _evidence, debug = manager.predict(image)
        expected = path.stem
        predicted, confidence = predictions[0]
        row = {"image": path.name, "expected": expected, "predicted": predicted, "confidence": round(confidence, 2), "pass": predicted == expected, "top3": [{"label": label, "confidence": round(score, 2)} for label, score in predictions], "debug": debug}
        rows.append(row)
        print(f"{path.name:24} expected={expected:14} predicted={predicted:14} confidence={confidence:6.2f}% {'PASS' if row['pass'] else 'FAIL'}")
    report = {"samples": len(rows), "passed": sum(row["pass"] for row in rows), "accuracy": sum(row["pass"] for row in rows) / len(rows) if rows else 0, "rows": rows}
    (ROOT / "backend" / "models" / "sample_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("samples", "passed", "accuracy")}, indent=2))
    return 0 if report["samples"] and report["passed"] == report["samples"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
