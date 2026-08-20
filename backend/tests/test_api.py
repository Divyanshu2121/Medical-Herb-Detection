from pathlib import Path
import cv2
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

ROOT=Path(__file__).resolve().parents[2]
SAMPLE=ROOT/"data"/"samples"/"tulsi.jpg"

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health(client):
    response=client.get("/api/health")
    assert response.status_code==200
    assert response.json()["status"]=="ok"
    assert response.json()["model_ready"] is True

def test_herb_lookup(client):
    herbs=client.get("/api/herbs")
    assert herbs.status_code==200
    assert len(herbs.json())>=21
    first=herbs.json()[0]
    detail=client.get(f"/api/herbs/{first['id']}")
    assert detail.status_code==200
    assert detail.json()["scientific_name"]
    assert detail.json()["application_types"]
    assert detail.json()["conditions"]

def test_prediction_endpoint(client):
    assert SAMPLE.exists(), "Run train_model.py before the API tests"
    with SAMPLE.open("rb") as image:
        response=client.post("/api/predict",files={"files":("tulsi.jpg",image,"image/jpeg")})
    assert response.status_code==200, response.text
    result=response.json()[0]
    assert len(result["predictions"])==3
    assert 0 <= result["top_prediction"]["confidence"] <= 100
    assert result["top_prediction"]["label"] == "Tulsi"
    assert result["top_prediction"]["visual_evidence"]
    assert result["status"] in {"high_confidence", "moderate_confidence", "possible_match", "low_confidence"}
    assert result["heatmap_url"].startswith("/media/")

def test_rejects_wrong_type(client):
    response=client.post("/api/predict",files={"files":("notes.txt",b"not an image","text/plain")})
    assert response.status_code==415

def test_saved_samples_use_their_own_labels():
    from backend.app.ml.model_loader import ModelManager
    manager = ModelManager()
    checked = 0
    for path in (ROOT / "data" / "samples").glob("*.jpg"):
        image = cv2.imread(str(path))
        assert image is not None
        predictions, _mask, _evidence, _debug = manager.predict(image)
        assert predictions[0][0] == path.stem
        checked += 1
    assert checked >= 10

def test_blank_image_is_not_forced_into_a_herb(client):
    from PIL import Image
    import io
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), "white").save(buffer, format="PNG")
    response = client.post("/api/predict", files={"files": ("blank.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200
    result = response.json()[0]
    assert result["status"] == "low_quality"
    assert result["top_prediction"] is None
