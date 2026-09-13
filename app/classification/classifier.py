"""
FILE PATH: SmartSpray/app/classification/classifier.py

PURPOSE:
    This file is the core inference engine for Module 3.
    It loads the trained EfficientNetB0 model exactly ONCE (singleton pattern),
    then runs disease classification on individual plant crops on demand.

    It follows the same architecture as app/detection/detector.py.

    Single responsibility: receive a BGR crop array, return predictions.
    No database code, no HTTP code, no business logic.

INPUT:
    A BGR numpy array (uint8) representing a single plant crop.
    Typically 224x224 pixels (resized by the caller).

OUTPUT:
    A dict with:
        - label:      str — predicted disease class
        - confidence: float — confidence score (0.0 to 1.0)
        - all_probs:  dict[str, float] — full probability vector

DEPENDENCIES:
    - tensorflow: for loading the .keras model and running inference
    - opencv-python (cv2): for color conversion and resizing
    - numpy: for array operations
    - app.classification.prediction: for constants
"""

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

from app.classification.prediction import CLASS_NAMES, MODEL_VERSION

# Set up a named logger for this module.
logger = logging.getLogger("classification.classifier")

# ── Constants ──────────────────────────────────────────────────────────────────

# Where the trained model weights live.
DEFAULT_WEIGHTS_PATH = Path("models/classification/best.keras")

# Class order file saved alongside the model during training.
CLASS_ORDER_PATH = Path("models/classification/class_order.json")

# EfficientNetB0 native input size.
IMAGE_SIZE = 224


class DiseaseClassifier:
    """
    Loads an EfficientNetB0 model once and exposes a predict() method.

    The model is loaded in __init__(), meaning it's loaded once when the
    first DiseaseClassifier instance is created, and stays in memory.
    We use a module-level _instance variable to ensure only one
    DiseaseClassifier is created across the entire FastAPI process.
    """

    def __init__(self, weights_path: Optional[Path] = None):
        """
        Load the EfficientNetB0 model and class order from disk.

        Args:
            weights_path: Path to best.keras. Defaults to DEFAULT_WEIGHTS_PATH.

        Raises:
            FileNotFoundError: if best.keras or class_order.json do not exist.
            ValueError: if class_order.json does not match CLASS_NAMES.
            RuntimeError: if the model file cannot be loaded by Keras.
        """
        if weights_path is None:
            weights_path = DEFAULT_WEIGHTS_PATH

        # ── Load class order ──────────────────────────────────────────────────
        if not CLASS_ORDER_PATH.exists():
            raise FileNotFoundError(
                f"Class order file not found at '{CLASS_ORDER_PATH}'.\n"
                f"Run the training notebook (Cell 12) to generate it."
            )

        with open(CLASS_ORDER_PATH, "r") as f:
            class_order_data = json.load(f)

        loaded_class_order = class_order_data.get("class_order", [])
        if loaded_class_order != CLASS_NAMES:
            raise ValueError(
                f"Class order mismatch!\n"
                f"  From class_order.json : {loaded_class_order}\n"
                f"  From prediction.py    : {CLASS_NAMES}\n"
                f"The model was trained with a different class ordering."
            )

        logger.info(f"Class order validated: {loaded_class_order}")

        # ── Load the model ─────────────────────────────────────────────────────
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights_path}'.\n"
                f"Run the training notebook (Cell 13) to copy best.keras."
            )

        logger.info(f"Loading EfficientNetB0 model from: {weights_path}")

        try:
            self._model = tf.keras.models.load_model(str(weights_path))
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model from '{weights_path}': {e}"
            ) from e

        self._weights_path = weights_path
        self._class_order = loaded_class_order
        logger.info("Model loaded successfully. Ready for inference.")

    def predict(self, crop_bgr: np.ndarray) -> dict:
        """
        Run disease classification on a single plant crop.

        Args:
            crop_bgr: BGR image as a numpy array (uint8), cropped to the plant
                      region. The caller should resize to 224x224; if not, this
                      method will resize automatically.

        Returns:
            A dict with:
                - "label":      The predicted disease class.
                - "confidence": The model's confidence (0.0 to 1.0).
                - "all_probs":  {class_name: probability} for all classes.

        Raises:
            ValueError: if the input array is empty or has an invalid shape.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("Received empty crop image for classification.")

        if len(crop_bgr.shape) != 3 or crop_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel BGR image, got shape {crop_bgr.shape}."
            )

        logger.debug(f"Running classification on crop (shape: {crop_bgr.shape})")

        # Step 1: BGR -> RGB (EfficientNet expects RGB)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        # Step 2: Resize to 224x224
        if crop_rgb.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            crop_rgb = cv2.resize(crop_rgb, (IMAGE_SIZE, IMAGE_SIZE))

        # Step 3: EfficientNet preprocessing (scales pixels correctly)
        processed = preprocess_input(crop_rgb.astype(np.float32))

        # Step 4: Add batch dimension -> (1, 224, 224, 3)
        batch = np.expand_dims(processed, axis=0)

        # Step 5: Run inference
        predictions = self._model.predict(batch, verbose=0)[0]

        # Step 6: Extract results
        predicted_idx = int(np.argmax(predictions))
        confidence = round(float(predictions[predicted_idx]), 4)
        label = self._class_order[predicted_idx]

        all_probs = {
            cls: round(float(predictions[i]), 4)
            for i, cls in enumerate(self._class_order)
        }

        logger.debug(f"  => {label} (confidence: {confidence:.4f})")

        return {
            "label": label,
            "confidence": confidence,
            "all_probs": all_probs,
        }

    def is_ready(self) -> bool:
        """Return True if the model is loaded and ready."""
        return self._model is not None

    @property
    def model_version(self) -> str:
        return MODEL_VERSION

    @property
    def class_order(self) -> list[str]:
        return list(self._class_order)


# ── Singleton ──────────────────────────────────────────────────────────────────

_instance: Optional[DiseaseClassifier] = None


def get_classifier() -> DiseaseClassifier:
    """
    Return the shared DiseaseClassifier instance, creating it if needed.

    This implements the lazy singleton pattern used in Module 2's detector.py.
    Model loads from disk on the first call only.
    """
    global _instance
    if _instance is None:
        _instance = DiseaseClassifier()
    return _instance
