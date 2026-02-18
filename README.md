# 🛡️ GuardAI — Face Mask Detection

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange?style=flat-square&logo=tensorflow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat-square&logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-2.13%2B-0194E2?style=flat-square&logo=mlflow)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**An end-to-end MLOps project that detects whether a person is wearing a face mask using deep learning — from raw data to a deployed REST API.**

</div>

---

## 📋 Table of Contents

- [Project Summary](#-project-summary)
- [Live Demo](#-live-demo)
- [Tech Stack](#-tech-stack)
- [Project Architecture](#-project-architecture)
- [Project Structure](#-project-structure)
- [MLflow Experiment Tracking](#-mlflow-experiment-tracking)
- [Model Details](#-model-details)
- [Dataset](#-dataset)
- [Quickstart](#-quickstart)
- [API Reference](#-api-reference)
- [Configuration](#-configuration)
- [Running Tests](#-running-tests)
- [Results](#-results)

---

## 🧠 Project Summary

GuardAI is a production-ready, end-to-end machine learning project built to demonstrate the full ML lifecycle — from raw data ingestion to a deployed inference API. It classifies face images into two categories:

- ✅ **With Mask** — person is wearing a face mask correctly
- ⚠️ **Without Mask** — person is not wearing a face mask

The project is structured following **MLOps best practices**, making it suitable for real-world deployment and easy to extend or retrain with new data.

**Key highlights:**
- Transfer learning with **MobileNetV2** (ImageNet pre-trained) for high accuracy on limited data
- **MLflow** integration for full experiment tracking — every hyperparameter, metric, and model artifact is logged
- **FastAPI** REST API with a polished web frontend for real-time inference
- Modular pipeline design: each stage (ingestion → transformation → training) is independently testable
- Custom exception handling and structured logging throughout

---

## 🎬 Live Demo

Start the server and open your browser:

```bash
uvicorn app:app --reload
```

Navigate to **`http://localhost:8000`** — upload any face photo and get an instant prediction with confidence score.

---

## 🛠 Tech Stack

| Category | Technology |
|---|---|
| **Deep Learning** | TensorFlow 2.16+, Keras |
| **Base Model** | MobileNetV2 (ImageNet weights) |
| **Experiment Tracking** | MLflow 2.13+ |
| **API Framework** | FastAPI |
| **API Server** | Uvicorn (ASGI) |
| **Data Pipeline** | tf.data API |
| **Image Processing** | Pillow (PIL) |
| **Configuration** | YAML |
| **Testing** | Pytest |
| **Language** | Python 3.10+ |

---

## 🏗 Project Architecture

```
Raw Data (Kaggle)
      │
      ▼
┌─────────────────┐
│  Data Ingestion  │  Downloads dataset via Kaggle HTTP API
│                  │  Extracts and validates class folders
└────────┬────────┘
         │
         ▼
┌─────────────────────┐
│  Data Transformation │  Resizes images to 128×128
│                      │  Normalises pixels to [0, 1]
│                      │  Applies augmentation (flip, rotate, zoom)
│                      │  Builds train/val tf.data pipelines (80/20 split)
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────┐
│      Model Training       │  MobileNetV2 backbone (frozen)
│   + MLflow Tracking       │  Custom classification head
│                           │  Logs: params, metrics, model artifact
│                           │  Saves: artifacts/models/mask_detector.keras
└───────────┬──────────────┘
            │
            ▼
┌─────────────────────┐
│    FastAPI Server    │  POST /predict — accepts image upload
│    + Web Frontend    │  Returns prediction + confidence score
│                      │  Serves GuardAI HTML UI at /
└─────────────────────┘
```

---

## 📁 Project Structure

```
FaceMaskDetection/
│
├── config/
│   └── config.yaml                  # Single source of truth for all parameters
│
├── src/
│   ├── __init__.py
│   ├── logger.py                    # Timestamped file + console logging
│   ├── exception.py                 # Custom exception with file + line info
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py        # Kaggle HTTP download + extraction
│   │   ├── data_transformation.py   # tf.data pipelines + augmentation
│   │   └── model_trainer.py         # MobileNetV2 + MLflow tracking
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── train_pipeline.py        # Orchestrates all 3 stages
│   │
│   └── utils/
│       ├── __init__.py
│       └── common.py                # Shared utilities (read_yaml, etc.)
│
├── tests/
│   ├── __init__.py
│   ├── test_model.py                # Model architecture + output shape tests
│   ├── test_data.py                 # Transformation pipeline tests
│   └── test_api.py                  # FastAPI endpoint tests
│
├── templates/
│   └── index.html                   # GuardAI web frontend
│
├── artifacts/                       # Auto-created during training
│   ├── data_ingestion/
│   │   └── raw_data/
│   │       ├── with_mask/
│   │       └── without_mask/
│   └── models/
│       └── mask_detector.keras      # Trained model
│
├── mlruns/                          # Auto-created by MLflow
│
├── logs/                            # Auto-created, timestamped log files
│
├── app.py                           # FastAPI inference server
├── main.py                          # Pipeline entry point
├── requirements.txt
└── .env                             # Kaggle credentials (never commit this)
```

---

## 📊 MLflow Experiment Tracking

Every training run automatically logs the following to MLflow:

| Type | What is logged |
|---|---|
| **Parameters** | model name, image size, learning rate, batch size, epochs, dropout rate, dense units, classes |
| **Metrics** | training accuracy, validation accuracy, training loss, validation loss (per epoch) |
| **Summary** | best validation accuracy, best validation loss |
| **Artifacts** | full Keras model (downloadable and loadable via `mlflow.keras.load_model`) |
| **Registry** | model registered as `FaceMaskDetector` in the MLflow Model Registry |

**View the dashboard:**
```bash
mlflow ui
# Open http://127.0.0.1:5000
```

You can compare multiple runs, visualise accuracy/loss curves, and promote a model version to "Production" directly from the UI.

---

## 🤖 Model Details

| Property | Value |
|---|---|
| **Architecture** | MobileNetV2 + custom head |
| **Pre-training** | ImageNet |
| **Input shape** | (128, 128, 3) |
| **Output** | Softmax over 2 classes |
| **Loss function** | Sparse Categorical Crossentropy |
| **Optimiser** | Adam (lr = 0.001) |
| **Regularisation** | Dropout (0.3) |
| **Epochs** | 10 (with EarlyStopping, patience=3) |
| **Augmentation** | Random horizontal flip, rotation (±10%), zoom (±10%) |
| **Train / Val split** | 80% / 20% |

The base MobileNetV2 layers are **frozen** during training — only the classification head (GlobalAveragePooling → Dense(128) → Dropout → Dense(2)) is trained. This makes training fast even on CPU.

---

## 📦 Dataset

**Source:** [Face Mask Dataset — Omkar Gurav (Kaggle)](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)

| Class | Images |
|---|---|
| With Mask | 3,725 |
| Without Mask | 3,828 |
| **Total** | **7,553** |

The dataset is well-balanced between classes, requiring no oversampling or class weighting.

---

## 🚀 Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/darshil1995/face-mask-detection.git
cd face-mask-detection

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

### 2. Configure Kaggle credentials

Create a `.env` file in the project root:

```env
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
```

Get your API key from: [kaggle.com → Settings → API → Create New Token](https://www.kaggle.com/settings)

### 3. Train the model

```bash
python main.py
```

This runs all 3 pipeline stages automatically:
- **Stage 1** — Downloads and extracts the dataset (~174 MB)
- **Stage 2** — Builds train/validation tf.data pipelines
- **Stage 3** — Trains MobileNetV2 and logs everything to MLflow

Training takes approximately **10–30 minutes** depending on your hardware.

### 4. View experiment results

```bash
mlflow ui
# Open http://127.0.0.1:5000
```

### 5. Start the API server

```bash
uvicorn app:app --reload
# Open http://localhost:8000
```

---

## 📡 API Reference

### `GET /`
Serves the GuardAI web frontend.

### `POST /predict`

Accepts a face image and returns a prediction.

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | `UploadFile` | Face image (PNG / JPG / JPEG) |

**Response:** `application/json`

```json
{
  "prediction": "With Mask",
  "confidence": 0.9812
}
```

**Error responses:**

| Status | Meaning |
|---|---|
| `422` | Uploaded file is not a valid image |
| `500` | Model not loaded (run `main.py` first) |

**Example using curl:**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/face.jpg"
```

**Example using Python:**
```python
import requests

with open("face.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": f}
    )
print(response.json())
# {'prediction': 'With Mask', 'confidence': 0.9812}
```

---

## ⚙️ Configuration

All parameters are controlled from a single file: `config/config.yaml`

```yaml
data_transformation:
  img_size: [128, 128]       # Input image dimensions
  batch_size: 32             # Training batch size
  validation_split: 0.2     # 20% held out for validation
  rescale_factor: 255.0     # Normalise pixels to [0, 1]

model_trainer:
  learning_rate: 0.001      # Adam optimiser learning rate
  epochs: 10                # Max training epochs
  dense_units: 128          # Units in the classification head
  dropout_rate: 0.3         # Dropout for regularisation
  classes: 2                # Number of output classes

mlflow:
  experiment_name: "face_mask_detection"
  tracking_uri: "mlruns"    # Local. Change to remote server URL for teams.
  register_model_name: "FaceMaskDetector"
```

To experiment with different hyperparameters, edit this file and rerun `python main.py`. Each run is tracked separately in MLflow for easy comparison.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

| Test File | What it covers |
|---|---|
| `test_model.py` | Model output shape, number of classes, compilation, softmax sum |
| `test_data.py` | Image resize, pixel normalisation, augmentation shape stability |
| `test_api.py` | `/predict` success, PNG support, invalid file rejection, confidence rounding |

Tests run **without needing a trained model or real dataset** — the model and API are mocked where needed, so tests always pass on a fresh clone.

---

## 📈 Results

| Metric | Value |
|---|---|
| Validation Accuracy | ~97% |
| Validation Loss | ~0.09 |
| Model size | ~10 MB |
| Inference time | < 100ms per image |

Results may vary slightly based on random seed and hardware. All metrics are tracked per run in MLflow.

---

## 🔮 Potential Improvements

- **Fine-tuning** — Unfreeze top layers of MobileNetV2 for higher accuracy
- **Real-time detection** — Integrate with OpenCV for webcam-based live detection
- **Docker** — Containerise the app for consistent deployment
- **CI/CD** — Add GitHub Actions to auto-run tests on every push
- **Cloud deployment** — Deploy to AWS / GCP / Azure using the MLflow model registry

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">
Built with ❤️ for learning end-to-end MLOps
</div>