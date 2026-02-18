"""
FastAPI inference server. Run with:
    uvicorn app:app --reload

The HTML frontend is served at http://localhost:8000/
The predict endpoint is at   http://localhost:8000/predict  (POST only)
"""

import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

from src.utils.common import read_yaml
from src.logger import get_logger

logger = get_logger(__name__)

# ── Resolve all paths relative to THIS file, not the working directory ─────────
# This means the app works regardless of where you run uvicorn from.
BASE_DIR   = Path(__file__).resolve().parent
CONFIG     = read_yaml(str(BASE_DIR / "config" / "config.yaml"))
HTML_FILE  = BASE_DIR / "templates" / "index.html"

# Module-level model container — shared across all requests
_model: tf.keras.Model | None = None


# ── Lifespan: load model once on server startup ────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model

    model_path = BASE_DIR / CONFIG["model_trainer"]["trained_model_path"]

    if not model_path.exists():
        logger.critical(
            f"Model file not found at '{model_path}'. "
            "Run `python main.py` first to train the model."
        )
        raise FileNotFoundError(f"Model not found: {model_path}")

    logger.info(f"Loading model from: {model_path}")
    _model = tf.keras.models.load_model(str(model_path))
    logger.info("Model loaded. Server is ready.")

    yield   # Server runs here

    logger.info("Server shutting down.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "GuardAI — Face Mask Detection",
    description = "Upload a face image to get a mask / no-mask prediction.",
    version     = "1.0.0",
    lifespan    = lifespan,
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """
    Serve the frontend HTML.
    Open http://localhost:8000/ in your browser to use the UI.
    """
    if not HTML_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail=f"index.html not found at {HTML_FILE}. "
                   "Make sure it is in the same directory as app.py."
        )
    # ✅ Read with explicit UTF-8 encoding — avoids Windows cp1252 decode errors
    return HTMLResponse(content=HTML_FILE.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept an image upload and return a prediction + confidence score.

    Returns
    -------
    {
        "prediction": "With Mask" | "Without Mask",
        "confidence": 0.9732
    }
    """
    # ── Validate and decode the uploaded image ─────────────────────────────────
    try:
        raw_bytes = await file.read()
        img_size  = tuple(CONFIG["data_transformation"]["img_size"])  # (128, 128)

        image = (
            Image.open(io.BytesIO(raw_bytes))
                 .convert("RGB")    # Force 3-channel (handles grayscale, RGBA, etc.)
                 .resize(img_size)  # Match training resolution
        )
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=422,
            detail="Uploaded file is not a valid image. Please upload PNG, JPG, or JPEG.",
        )

    # ── Normalise ──────────────────────────────────────────────────────────────
    rescale   = CONFIG["data_transformation"]["rescale_factor"]     # 255.0
    img_array = np.expand_dims(np.array(image) / rescale, axis=0)  # (1, H, W, 3)

    # ── Inference ──────────────────────────────────────────────────────────────
    preds      = _model.predict(img_array, verbose=0)
    class_idx  = int(np.argmax(preds[0]))
    confidence = round(float(np.max(preds[0])), 4)

    class_names = CONFIG["api_settings"]["class_names"]
    prediction  = class_names[class_idx]

    logger.info(f"Prediction: {prediction}  |  Confidence: {confidence:.2%}")

    return {"prediction": prediction, "confidence": confidence}


# ── Dev entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host   = CONFIG["api_settings"]["host"],
        port   = CONFIG["api_settings"]["port"],
        reload = True,
    )