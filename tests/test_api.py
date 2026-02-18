"""
Integration tests for the FastAPI /predict endpoint.
"""

import io
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from PIL import Image


# ── Shared mock model ──────────────────────────────────────────────────────────
def _make_mock_model():
    """Return a MagicMock that looks like a compiled Keras model."""
    mock = MagicMock()
    # Simulate softmax output: "With Mask" wins with 95% confidence
    mock.predict.return_value = np.array([[0.05, 0.95]])
    return mock


# ── Patch at import time so lifespan doesn't crash ────────────────────────────
@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with the model load patched out.

    We patch both `tf.keras.models.load_model` (called inside lifespan) and
    `app._model` so predict() uses our mock.
    """
    mock_model = _make_mock_model()

    with patch("app.tf.keras.models.load_model", return_value=mock_model), \
         patch("app.Path.exists", return_value=True):   # pretend model file exists
        from app import app
        import app as app_module
        app_module._model = mock_model   # inject directly
        yield TestClient(app)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_predict_success(client):
    """POST /predict with a valid JPEG should return prediction + confidence."""
    buf = io.BytesIO()
    Image.new("RGB", (128, 128)).save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", buf, "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    assert "prediction"  in data
    assert "confidence"  in data
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["prediction"] in ["With Mask", "Without Mask"]


def test_predict_png_also_works(client):
    """PNG uploads should work identically to JPEG."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.png", buf, "image/png")},
    )
    assert response.status_code == 200


def test_invalid_file_type_returns_422(client):
    """
    Non-image binary data should return HTTP 422 Unprocessable Entity.
    ✅ FIX: Original test asserted != 200, which was too loose. Now we check
    the exact error code our app returns.
    """
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"this is plain text", "text/plain")},
    )
    assert response.status_code == 422


def test_response_confidence_is_rounded(client):
    """Confidence should be rounded to 4 decimal places (see app.py)."""
    buf = io.BytesIO()
    Image.new("RGB", (128, 128)).save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", buf, "image/jpeg")},
    )
    confidence = response.json()["confidence"]
    # max 4 decimal places
    assert round(confidence, 4) == confidence
