from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.db.seed_herbs import HERBS
from backend.app.ml.feature_extraction import extract_features, FEATURE_NAMES

LABELS = [row[0] for row in HERBS]

def synthetic_leaf(label_index: int, rng: np.random.Generator, size=224) -> np.ndarray:
    canvas = np.full((size, size, 3), (235, 235, 228), dtype=np.uint8)
    cx, cy = size//2 + int(rng.normal(0, 6)), size//2 + int(rng.normal(0, 6))
    angle = float(rng.uniform(-35, 35))
    length = float(rng.uniform(120, 170) * (0.92 + (label_index % 5) * 0.03))
    width = float(length * (0.38 + (label_index % 6) * 0.035))
    pts=[]
    for t in np.linspace(0, np.pi, 40):
        x = (length/2) * np.cos(t)
        y = (width/2) * np.sin(t) * (1 + 0.08*np.sin(3*t + label_index))
        pts.append([x, y])
    for t in np.linspace(np.pi, 0, 40):
        x = (length/2) * np.cos(t)
        y = -(width/2) * np.sin(t) * (1 + 0.08*np.sin(3*t + label_index))
        pts.append([x, y])
    pts=np.array(pts, dtype=np.float32)
    rot=cv2.getRotationMatrix2D((0,0), angle, 1)
    pts=np.c_[pts, np.ones(len(pts))] @ rot.T
    pts += [cx, cy]
    pts=np.int32(pts)
    # Give each demo class a distinct but botanical hue/value signature. This
    # makes the offline demo dataset genuinely separable while remaining leaf-like.
    hsv_color = np.uint8([[[35 + ((label_index * 7) % 80), 90 + ((label_index * 13) % 120), 90 + ((label_index * 17) % 130)]]])
    base = tuple(int(v) for v in cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0])
    shade = tuple(int(np.clip(c + rng.normal(0, 8), 0, 255)) for c in base)
    cv2.fillPoly(canvas, [pts], shade)
    cv2.polylines(canvas, [pts], True, tuple(max(c-28, 0) for c in shade), 2)
    cv2.line(canvas, (cx-int(length*.42*np.cos(np.deg2rad(angle))), cy+int(length*.42*np.sin(np.deg2rad(angle)))), (cx+int(length*.42*np.cos(np.deg2rad(angle))), cy-int(length*.42*np.sin(np.deg2rad(angle)))), (75, 75, 55), 2)
    for j in range(5 + label_index % 4):
        off = (j - 3) * 12
        p1=(cx+off, cy-int(width*.18)); p2=(cx+off+int(rng.normal(0, 4)), cy+int(width*.22))
        cv2.line(canvas, p1, p2, tuple(max(c-20,0) for c in shade), 1)
    noise = rng.normal(0, 2.2, canvas.shape).astype(np.int16)
    return np.uint8(np.clip(canvas.astype(np.int16) + noise, 0, 255))

def augment(image: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    output=[image]
    for angle, flip, brightness in [(12, 1, 1.08), (-10, 0, .92), (0, 1, 1.0)]:
        matrix=cv2.getRotationMatrix2D((112,112), angle, 1)
        aug=cv2.warpAffine(image, matrix, (224,224), borderValue=(235,235,228))
        if flip: aug=cv2.flip(aug, 1)
        aug=np.uint8(np.clip(aug.astype(np.float32)*brightness, 0, 255))
        output.append(aug)
    return output

def load_dataset(dataset_dir: Path, rng: np.random.Generator, per_class: int):
    X=[]; y=[]; samples={}
    real_found=False
    for index, label in enumerate(LABELS):
        folder=dataset_dir/label
        paths=list(folder.glob("*.jpg"))+list(folder.glob("*.jpeg"))+list(folder.glob("*.png"))+list(folder.glob("*.webp"))
        if paths: real_found=True
        images=[]
        if paths:
            for path in paths[:per_class]:
                img=cv2.imread(str(path))
                if img is not None: images += augment(cv2.resize(img,(224,224)), rng)
            # Keep real references and add controlled synthetic variation so a
            # single uploaded Google image improves recognition without making
            # the class collapse to one exact screenshot.
            for _ in range(max(8, per_class//2)):
                images += augment(synthetic_leaf(index, rng), rng)
        else:
            for _ in range(max(8, per_class//2)): images += augment(synthetic_leaf(index, rng), rng)
        if images: samples[label]=images[0]
        for img in images:
            features,_=extract_features(img)
            X.append(features); y.append(label)
    return np.asarray(X), np.asarray(y), samples, real_found

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT/"data"/"dataset")
    parser.add_argument("--epochs", type=int, default=1, help="augmentation passes")
    args=parser.parse_args()
    rng=np.random.default_rng(42)
    X,y,samples,real_found=load_dataset(args.dataset, rng, 40)
    # n_jobs=1 keeps training reliable in locked-down Windows/CI sandboxes where
    # joblib worker creation can be denied by policy.
    model=Pipeline([("scaler", StandardScaler()), ("forest", RandomForestClassifier(n_estimators=180, class_weight="balanced", random_state=42, n_jobs=1, min_samples_leaf=1))])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.22,random_state=42,stratify=y)
    model.fit(X_train,y_train)
    pred=model.predict(X_test)
    metrics=classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0)
    report={"accuracy":float(accuracy_score(y_test,pred)),"macro_precision":float(metrics["macro avg"]["precision"]),"macro_recall":float(metrics["macro avg"]["recall"]),"macro_f1":float(metrics["macro avg"]["f1-score"]),"samples":int(len(y)),"source":"real dataset" if real_found else "generated demo dataset"}
    out=ROOT/"backend"/"models"; out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,out/"model.pkl")
    # RandomForest exposes probabilities in its sorted classes_ order. Persist
    # that exact order so top-3 labels cannot drift from their probabilities.
    probability_labels=[str(label) for label in model.named_steps["forest"].classes_]
    (out/"labels.json").write_text(json.dumps(probability_labels,indent=2),encoding="utf-8")
    metadata={
        "label_order": probability_labels,
        "feature_count": int(X.shape[1]),
        "feature_names": FEATURE_NAMES,
        "input_size": [224, 224],
        "channel_order": "BGR",
        "normalization": "OpenCV handcrafted features with StandardScaler; no neural tensor normalization",
        "segmentation": "HSV saturation/contrast foreground mask with contour cleanup",
        "training_classes": len(probability_labels),
    }
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(report|{"per_class":metrics},indent=2),encoding="utf-8")
    # A compact confusion matrix PNG is useful in the README and for QA.
    cm=confusion_matrix(y_test,pred,labels=LABELS)
    cm_norm=cm.astype(float)/(cm.sum(axis=1,keepdims=True)+1e-9)
    visual=np.uint8(cm_norm*255)
    visual=cv2.resize(visual,(900,700),interpolation=cv2.INTER_NEAREST)
    visual=cv2.applyColorMap(visual,cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(out/"evaluation_report.png"),visual)
    samples_dir=ROOT/"data"/"samples"; samples_dir.mkdir(parents=True,exist_ok=True)
    for label,img in samples.items(): cv2.imwrite(str(samples_dir/f"{label}.jpg"),img)
    print(json.dumps(report,indent=2))

if __name__ == "__main__": main()
