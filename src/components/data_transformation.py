"""
Builds tf.data pipelines for training and validation.
"""

import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

# Fixed seed for reproducible train/val splits and augmentation
_SEED = 42


class DataTransformation:
    """Builds and pre-processes tf.data pipelines."""

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : The `data_transformation` section of config.yaml.
        """
        self.config = config
        self.img_size: tuple = tuple(config["img_size"])   # e.g. (128, 128)
        self.batch_size: int  = config["batch_size"]
        self.rescale: float   = config["rescale_factor"]   # 255.0
        self.val_split: float = config["validation_split"] # 0.2

    # ── Public API ─────────────────────────────────────────────────────────────

    def build_datasets(
        self, data_dir: str
    ) -> tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Read images from `data_dir` and return (train_ds, val_ds).

        Keras infers class labels automatically from sub-folder names, e.g.:
            data_dir/
              with_mask/     → label 1
              without_mask/  → label 0

        Parameters
        ----------
        data_dir : Root directory containing one sub-folder per class.
        """
        try:
            logger.info(f"Building datasets from directory: {data_dir}")

            common_kwargs = dict(
                directory   = data_dir,
                image_size  = self.img_size,
                batch_size  = None,              # Batching is done in get_pipeline()
                label_mode  = "int",             # sparse integer labels for sparse_categorical_crossentropy
                validation_split = self.val_split,
                seed        = _SEED,
            )

            # ✅ image_dataset_from_directory uses subset= to create the split
            raw_train = tf.keras.utils.image_dataset_from_directory(
                subset="training", **common_kwargs
            )
            raw_val = tf.keras.utils.image_dataset_from_directory(
                subset="validation", **common_kwargs
            )

            # Store class names for logging / downstream use
            self.class_names = raw_train.class_names
            logger.info(f"Classes found: {self.class_names}")

            train_ds = self.get_pipeline(raw_train, is_train=True)
            val_ds   = self.get_pipeline(raw_val,   is_train=False)

            return train_ds, val_ds

        except Exception as e:
            raise CustomException(e, sys) from e

    def get_pipeline(
        self, dataset: tf.data.Dataset, is_train: bool = True
    ) -> tf.data.Dataset:
        """
        Apply normalisation (+ augmentation for training) and return a
        batched, pre-fetched dataset ready for model.fit().

        Parameters
        ----------
        dataset  : Raw tf.data.Dataset of (image, label) pairs.
        is_train : If True, apply random augmentation.
        """
        # ── Normalise pixel values to [0, 1] ──────────────────────────────────
        dataset = dataset.map(
            lambda x, y: (tf.cast(x, tf.float32) / self.rescale, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        # ── Training-only augmentation ─────────────────────────────────────────
        if is_train:
            augment = tf.keras.Sequential([
                layers.RandomFlip(self.config["random_flip"], seed=_SEED),
                layers.RandomRotation(self.config["random_rotation"], seed=_SEED),
                layers.RandomZoom(self.config["random_zoom"], seed=_SEED),
            ])
            dataset = dataset.map(
                lambda x, y: (augment(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        # ── Batch + prefetch ───────────────────────────────────────────────────
        return dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
