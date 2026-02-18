"""

Builds a MobileNetV2-based transfer learning model, trains it, logs every
metric/parameter/artifact to MLflow, and saves the trained model.

"""

import os
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
import mlflow
import mlflow.keras

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


class ModelTrainer:
    """Builds, trains, and saves the face-mask classifier."""

    def __init__(self, trainer_config: dict, mlflow_config: dict):
        """
        Parameters
        ----------
        trainer_config : The `model_trainer` section of config.yaml.
        mlflow_config  : The `mlflow` section of config.yaml.
        """
        self.config        = trainer_config
        self.mlflow_config = mlflow_config

    # ── Model architecture ─────────────────────────────────────────────────────

    def build_model(self) -> tf.keras.Model:
        """
        Construct a MobileNetV2 feature extractor topped with a custom
        classification head.

        Returns
        -------
        A compiled tf.keras.Model ready for training.
        """
        try:
            logger.info("Building MobileNetV2 model architecture...")

            # ── Frozen base (transfer learning) ───────────────────────────────
            base_model = MobileNetV2(
                weights      = self.config["weights"],        # "imagenet"
                include_top  = self.config["include_top"],    # False → remove ImageNet head
                input_shape  = (*self.config["img_size"], 3), # e.g. (128, 128, 3)
            )
            base_model.trainable = False   # Freeze all layers initially

            # ── Classification head ────────────────────────────────────────────
            model = tf.keras.Sequential([
                base_model,
                tf.keras.layers.GlobalAveragePooling2D(),            # Reduce spatial dims
                tf.keras.layers.Dense(
                    self.config["dense_units"], activation="relu"
                ),
                tf.keras.layers.Dropout(self.config["dropout_rate"]),
                tf.keras.layers.Dense(
                    self.config["classes"], activation="softmax"     # 2 classes
                ),
            ], name="MaskDetector")

            model.compile(
                optimizer = tf.keras.optimizers.Adam(
                    learning_rate=self.config["learning_rate"]
                ),
                loss    = "sparse_categorical_crossentropy",
                metrics = ["accuracy"],
            )

            logger.info(f"Model built. Total params: {model.count_params():,}")
            return model

        except Exception as e:
            raise CustomException(e, sys) from e

    # ── Training ───────────────────────────────────────────────────────────────

    def initiate_training(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
    ) -> None:
        """
        Train the model with MLflow tracking.

        All hyperparameters are logged as MLflow params.
        Train / val accuracy and loss are logged per epoch.
        The final model is logged as an MLflow artifact and saved to disk.

        Parameters
        ----------
        train_ds : Batched, augmented training dataset.
        val_ds   : Batched validation dataset (no augmentation).
        """
        try:
            # ── MLflow setup ───────────────────────────────────────────────────
            mlflow.set_tracking_uri(self.mlflow_config["tracking_uri"])
            mlflow.set_experiment(self.mlflow_config["experiment_name"])

            with mlflow.start_run(run_name=self.mlflow_config["run_name"]):

                # ── Log hyperparameters ────────────────────────────────────────
                mlflow.log_params({
                    "model_name"    : self.config["model_name"],
                    "img_size"      : str(self.config["img_size"]),
                    "batch_size"    : train_ds.element_spec[0].shape[0],
                    "epochs"        : self.config["epochs"],
                    "learning_rate" : self.config["learning_rate"],
                    "dense_units"   : self.config["dense_units"],
                    "dropout_rate"  : self.config["dropout_rate"],
                    "classes"       : self.config["classes"],
                    "weights"       : self.config["weights"],
                })

                model = self.build_model()

                # ── Callbacks ──────────────────────────────────────────────────
                callbacks = [
                    # Stop early if val_loss stops improving for 3 epochs
                    tf.keras.callbacks.EarlyStopping(
                        monitor   = "val_loss",
                        patience  = 3,
                        restore_best_weights = True,
                        verbose   = 1,
                    ),
                    # Log each epoch's metrics to MLflow automatically
                    mlflow.keras.MlflowCallback(),
                ]

                logger.info("Starting Phase 1: Training classification head (base frozen)...")
                history = model.fit(
                    train_ds,
                    validation_data = val_ds,
                    epochs          = self.config["epochs"],
                    callbacks       = callbacks,
                )

                # ── Log final summary metrics ──────────────────────────────────
                best_val_acc  = max(history.history["val_accuracy"])
                best_val_loss = min(history.history["val_loss"])

                mlflow.log_metrics({
                    "best_val_accuracy" : best_val_acc,
                    "best_val_loss"     : best_val_loss,
                })

                logger.info(
                    f"Training complete — best val_accuracy: {best_val_acc:.4f}, "
                    f"best val_loss: {best_val_loss:.4f}"
                )

                # ── Save model to disk ─────────────────────────────────────────
                save_path = Path(self.config["trained_model_path"])
                save_path.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(save_path))
                logger.info(f"Model saved to disk: {save_path}")

                # ── Log model to MLflow Model Registry ────────────────────────
                mlflow.keras.log_model(
                    model,
                    artifact_path       = "model",
                    registered_model_name = self.mlflow_config["register_model_name"],
                )
                logger.info(
                    f"Model registered in MLflow as "
                    f"'{self.mlflow_config['register_model_name']}'"
                )

        except Exception as e:
            raise CustomException(e, sys) from e
