"""
Downloads the face-mask dataset directly via the Kaggle HTTP API (not the
buggy kaggle-api SDK which returns a 0-byte zip for this dataset).

How it works:
  - Uses requests + Kaggle HTTP API with Basic Auth (username + key)
  - Streams the zip download so large files don't exhaust RAM
  - Extracts and flattens the inner 'data/' folder automatically
  - Skips everything if class folders already exist on disk
"""

import io
import os
import sys
import shutil
import zipfile
from pathlib import Path
from dotenv import load_dotenv
import requests

from src.logger import get_logger
from src.exception import CustomException

# ✅ Load .env before reading any env vars
load_dotenv()

logger = get_logger(__name__)

# Kaggle dataset HTTP endpoint (bypasses the broken SDK)
_KAGGLE_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/{dataset}"
)


class DataIngestion:
    """Downloads and extracts the Kaggle dataset via HTTP."""

    def __init__(self, config: dict):
        self.config = config

    def initiate_ingestion(self) -> bool:
        try:
            unzip_dir = Path(self.config["unzip_dir"])

            # ── Skip if class folders already exist ────────────────────────────
            if unzip_dir.exists() and any(d.is_dir() for d in unzip_dir.iterdir()):
                logger.info(f"Data already present at '{unzip_dir}'. Skipping download.")
                return True

            # ── Load credentials ───────────────────────────────────────────────
            username = os.getenv("KAGGLE_USERNAME")
            api_key  = os.getenv("KAGGLE_KEY")

            if not username or not api_key:
                raise EnvironmentError(
                    "KAGGLE_USERNAME or KAGGLE_KEY missing from .env file."
                )

            # ── Download zip via HTTP streaming ────────────────────────────────
            dataset_url = self.config["dataset_download_url"]  # e.g. omkargurav/face-mask-dataset
            url = _KAGGLE_DOWNLOAD_URL.format(dataset=dataset_url)

            logger.info(f"Downloading dataset from: {url}")

            response = requests.get(
                url,
                auth=(username, api_key),   # Kaggle uses HTTP Basic Auth
                stream=True,                # Stream so we don't load 174MB into RAM at once
                timeout=120,
            )

            if response.status_code != 200:
                raise ConnectionError(
                    f"Kaggle API returned HTTP {response.status_code}. "
                    "Check your KAGGLE_USERNAME and KAGGLE_KEY in .env."
                )

            # ── Read streamed content into memory ──────────────────────────────
            logger.info("Download complete. Reading zip contents...")
            zip_bytes = io.BytesIO()
            total = 0
            for chunk in response.iter_content(chunk_size=8192):
                zip_bytes.write(chunk)
                total += len(chunk)

            logger.info(f"Downloaded {total / 1_000_000:.1f} MB")

            if total == 0:
                raise ValueError(
                    "Downloaded file is 0 bytes. "
                    "Your Kaggle credentials may be invalid or the dataset URL is wrong."
                )

            # ── Extract zip ────────────────────────────────────────────────────
            zip_bytes.seek(0)
            unzip_dir.mkdir(parents=True, exist_ok=True)

            logger.info("Extracting zip...")
            with zipfile.ZipFile(zip_bytes) as zf:
                zf.extractall(unzip_dir)

            # ── Flatten extra 'data/' wrapper folder if present ────────────────
            # Kaggle packages this dataset as: archive.zip → data/with_mask + data/without_mask
            # We want:                          raw_data/with_mask + raw_data/without_mask
            data_subdir = unzip_dir / "data"
            if data_subdir.exists() and data_subdir.is_dir():
                logger.info("Flattening inner 'data/' folder...")
                for item in data_subdir.iterdir():
                    shutil.move(str(item), str(unzip_dir / item.name))
                data_subdir.rmdir()

            # ── Verify expected folders exist ──────────────────────────────────
            expected = self.config.get("expected_folders", [])
            for folder in expected:
                if not (unzip_dir / folder).exists():
                    raise FileNotFoundError(
                        f"Expected class folder '{folder}' not found after extraction. "
                        f"Found: {[d.name for d in unzip_dir.iterdir()]}"
                    )

            logger.info(
                f"Dataset ready at '{unzip_dir}'. "
                f"Classes: {[d.name for d in unzip_dir.iterdir() if d.is_dir()]}"
            )
            return True

        except Exception as e:
            logger.error(f"Data ingestion failed: {e}")
            raise CustomException(e, sys) from e