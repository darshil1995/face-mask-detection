"""
Orchestrates the full ML lifecycle:
    DataIngestion → DataTransformation → ModelTrainer

Each stage is logged and errors bubble up as CustomException so the root
cause is always traceable.
"""

import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.utils.common import read_yaml
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

# ✅ Single source of truth: config loaded once at module level
CONFIG = read_yaml("config/config.yaml")


class TrainingPipeline:
    """Runs the end-to-end training workflow."""

    def run_pipeline(self) -> None:
        try:
            # ── Stage 1: Data Ingestion ────────────────────────────────────────
            logger.info("=" * 60)
            logger.info("STAGE 1 >> Data Ingestion")
            logger.info("=" * 60)

            ingestion = DataIngestion(CONFIG["data_ingestion"])
            ingestion.initiate_ingestion()

            # ── Stage 2: Data Transformation ──────────────────────────────────
            logger.info("=" * 60)
            logger.info("STAGE 2 >> Data Transformation")
            logger.info("=" * 60)

            transformation = DataTransformation(CONFIG["data_transformation"])
            train_ds, val_ds = transformation.build_datasets(
                data_dir=CONFIG["data_ingestion"]["unzip_dir"]
            )

            # ── Stage 3: Model Training (with MLflow) ─────────────────────────
            logger.info("=" * 60)
            logger.info("STAGE 3 >> Model Training + MLflow Tracking")
            logger.info("=" * 60)

            trainer = ModelTrainer(
                trainer_config = CONFIG["model_trainer"],
                mlflow_config  = CONFIG["mlflow"],
            )
            trainer.initiate_training(train_ds, val_ds)

            logger.info("=" * 60)
            logger.info("Pipeline completed successfully.")
            logger.info("=" * 60)

        except Exception as e:
            logger.critical(f"Pipeline failed: {e}")
            raise CustomException(e, sys) from e
