"""
Unit tests for ModelTrainer component.
"""

import pytest
import tensorflow as tf
from unittest.mock import patch, MagicMock
from src.components.model_trainer import ModelTrainer
from src.utils.common import read_yaml

CONFIG = read_yaml("config/config.yaml")


@pytest.fixture
def trainer():
    """Provide a ModelTrainer instance with real config."""
    return ModelTrainer(
        trainer_config = CONFIG["model_trainer"],
        mlflow_config  = CONFIG["mlflow"],
    )


def test_model_output_layer(trainer):
    """The final Dense layer must have exactly `classes` units (default: 2)."""
    model = trainer.build_model()
    output_units = model.layers[-1].units  # ✅ Access .units on Dense layer directly
    assert output_units == CONFIG["model_trainer"]["classes"], (
        f"Expected {CONFIG['model_trainer']['classes']} output units, "
        f"got {output_units}"
    )


def test_model_output_shape(trainer):
    """
    A forward pass with a dummy batch must return shape (batch, classes).
    This catches shape mismatches between config and model definition.
    """
    model   = trainer.build_model()
    img_size = CONFIG["model_trainer"]["img_size"]
    dummy   = tf.zeros([2, *img_size, 3])   # Batch of 2 images
    preds   = model(dummy, training=False)
    assert preds.shape == (2, CONFIG["model_trainer"]["classes"])


def test_model_is_compiled(trainer):
    """
    After build_model(), the model must be compiled (optimizer attached).
    ✅ FIX: Use model.optimizer is not None — more reliable than model.compiled.
    """
    model = trainer.build_model()
    assert model.optimizer is not None, "Model must be compiled before training."


def test_softmax_output_sums_to_one(trainer):
    """Softmax probabilities across classes must sum to 1 (within float tolerance)."""
    model    = trainer.build_model()
    img_size = CONFIG["model_trainer"]["img_size"]
    dummy    = tf.random.uniform([4, *img_size, 3])
    preds    = model(dummy, training=False)
    row_sums = tf.reduce_sum(preds, axis=1).numpy()
    for s in row_sums:
        assert abs(s - 1.0) < 1e-5, f"Softmax sum should be 1.0, got {s}"
