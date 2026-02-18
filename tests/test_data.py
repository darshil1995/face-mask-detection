"""
Tests for DataIngestion and DataTransformation components.
"""

import os
import pytest
import tensorflow as tf
from src.components.data_transformation import DataTransformation
from src.utils.common import read_yaml

CONFIG = read_yaml("config/config.yaml")


@pytest.mark.skipif(
    not os.path.exists(CONFIG["data_ingestion"]["unzip_dir"]),
    reason="Raw data not downloaded yet. Run main.py first.",
)
def test_data_ingestion_path_exists():
    """Check that the ingestion component created the raw data directory."""
    unzip_dir = CONFIG["data_ingestion"]["unzip_dir"]
    assert os.path.exists(unzip_dir), f"Expected data at: {unzip_dir}"
    assert os.listdir(unzip_dir), f"Data directory is empty: {unzip_dir}"


@pytest.mark.skipif(
    not os.path.exists(CONFIG["data_ingestion"]["unzip_dir"]),
    reason="Raw data not downloaded yet. Run main.py first.",
)
def test_class_balance():
    """Ensure both expected class folders exist in the dataset directory."""
    expected  = CONFIG["data_ingestion"]["expected_folders"]
    found     = os.listdir(CONFIG["data_ingestion"]["unzip_dir"])
    for folder in expected:
        assert folder in found, (
            f"Expected class folder '{folder}' not found. Found: {found}"
        )


def test_transformation_output_shape():
    """
    Verify that get_pipeline() resizes images and normalises pixel values.

    We build a synthetic dataset that mimics what image_dataset_from_directory
    returns (raw 256×256 images) so no real data is required.
    """
    img_size   = CONFIG["data_transformation"]["img_size"]    # [128, 128]
    batch_size = CONFIG["data_transformation"]["batch_size"]  # 32

    # Synthetic 256×256 images with integer labels (matches label_mode="int")
    dummy_imgs   = tf.random.uniform([batch_size, 256, 256, 3]) * 255.0
    dummy_labels = tf.zeros([batch_size], dtype=tf.int32)
    raw_ds = tf.data.Dataset.from_tensor_slices((dummy_imgs, dummy_labels))

    xfm = DataTransformation(CONFIG["data_transformation"])
    processed = xfm.get_pipeline(raw_ds, is_train=False)

    for images, labels in processed.take(1):
        # ── Shape ──────────────────────────────────────────────────────────────
        assert images.shape == (batch_size, img_size[0], img_size[1], 3), (
            f"Expected shape {(batch_size, *img_size, 3)}, got {images.shape}"
        )
        # ── Normalisation ──────────────────────────────────────────────────────
        assert float(tf.reduce_max(images)) <= 1.0,  "Pixel values must be ≤ 1.0"
        assert float(tf.reduce_min(images)) >= 0.0,  "Pixel values must be ≥ 0.0"


def test_augmentation_does_not_break_shape():
    """Training pipeline with augmentation must not alter batch shape."""
    img_size   = CONFIG["data_transformation"]["img_size"]
    batch_size = CONFIG["data_transformation"]["batch_size"]

    dummy_imgs   = tf.random.uniform([batch_size, *img_size, 3]) * 255.0
    dummy_labels = tf.zeros([batch_size], dtype=tf.int32)
    raw_ds = tf.data.Dataset.from_tensor_slices((dummy_imgs, dummy_labels))

    xfm = DataTransformation(CONFIG["data_transformation"])
    processed = xfm.get_pipeline(raw_ds, is_train=True)  # ← augmentation ON

    for images, _ in processed.take(1):
        assert images.shape[1:] == (img_size[0], img_size[1], 3)
