"""
Entry point. Run with:
    python main.py
"""

import sys

from src.pipeline.train_pipeline import TrainingPipeline
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


def main() -> None:
    try:
        logger.info("Launching Face Mask Detection training pipeline...")
        pipeline = TrainingPipeline()
        pipeline.run_pipeline()
        logger.info("Training pipeline finished. Model ready for deployment.")

    except Exception as e:
        logger.critical(f"Fatal error in main: {e}")
        raise CustomException(e, sys) from e


if __name__ == "__main__":
    main()
