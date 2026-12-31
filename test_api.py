"""Integration tests for FastAPI backend endpoints using TestClient."""

import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


def _make_data_url(img_gray: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_gray).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_png_bytes(img_gray: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_gray).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "models_loaded" in body


def test_overview_and_architecture(client):
    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert "mnist" in ov.json()

    arch = client.get("/api/architecture")
    assert arch.status_code == 200
    assert len(arch.json()["pipeline_steps"]) == 7


def test_predict_blank_returns_400(client):
    blank = np.full((220, 220), 255, dtype=np.uint8)
    res = client.post("/api/predict", json={
        "image": _make_data_url(blank),
        "mode": "digits",
        "source": "canvas",
        "save_history": False,
    })
    assert res.status_code == 400
    assert "No" in res.json()["detail"]


def test_predict_digit_and_explain_when_models_exist(client):
    health = client.get("/api/health").json()
    if not health["models_loaded"]["mnist"]:
        pytest.skip("MNIST model not trained yet")

    img = np.full((240, 240), 255, dtype=np.uint8)
    cv2.putText(img, "3", (55, 190), cv2.FONT_HERSHEY_SIMPLEX, 6.0, 0, 18, cv2.LINE_AA)

    res = client.post("/api/predict", json={
        "image": _make_data_url(img),
        "mode": "digits",
        "source": "canvas",
        "save_history": False,
    })
    assert res.status_code == 200
    body = res.json()
    assert len(body["top5"]) == 5
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["preview_28x28"].startswith("data:image/png;base64,")

    exp = client.post("/api/explain", json={
        "image": _make_data_url(img),
        "mode": "digits",
        "source": "canvas",
    })
    assert exp.status_code == 200
    eb = exp.json()
    assert eb["overlay"].startswith("data:image/png;base64,")
    assert len(eb["feature_maps"]) == 3


def test_predict_upload_and_history_export(client):
    health = client.get("/api/health").json()
    if not health["models_loaded"]["mnist"]:
        pytest.skip("MNIST model not trained yet")

    img = np.full((220, 220), 255, dtype=np.uint8)
    cv2.putText(img, "8", (55, 175), cv2.FONT_HERSHEY_SIMPLEX, 5.5, 0, 16, cv2.LINE_AA)
    res = client.post(
        "/api/predict-upload",
        files={"file": ("digit8.png", _make_png_bytes(img), "image/png")},
        data={"mode": "digits", "save_history": "true"},
    )
    assert res.status_code == 200
    hid = res.json().get("history_id")
    assert hid is not None

    csv_res = client.get("/api/history/export")
    assert csv_res.status_code == 200
    assert "predicted_label" in csv_res.text

    del_res = client.delete(f"/api/history/{hid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_predict_word_segmentation_when_emnist_exists(client):
    health = client.get("/api/health").json()
    if not health["models_loaded"]["emnist"]:
        pytest.skip("EMNIST model not trained yet")

    img = np.full((140, 420), 255, dtype=np.uint8)
    cv2.putText(img, "CAT", (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 3.3, 0, 10, cv2.LINE_AA)
    res = client.post("/api/predict-word", json={
        "image": _make_data_url(img),
        "engine": "segmentation",
        "source": "canvas",
        "save_history": False,
    })
    assert res.status_code == 200
    body = res.json()
    assert len(body["characters"]) >= 2
    assert body["annotated_image"].startswith("data:image/png;base64,")


def test_invalid_mode_returns_422(client):
    res = client.post("/api/predict", json={
        "image": "data:image/png;base64,abcd",
        "mode": "invalid_mode",
    })
    assert res.status_code == 422


def test_missing_metrics_returns_404(client):
    res = client.get("/api/metrics/nonexistent")
    assert res.status_code == 404
