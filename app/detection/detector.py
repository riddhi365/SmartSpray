"""
FILE PATH: SmartSpray/app/detection/detector.py

PURPOSE:
    This file is the core inference engine for Module 2.
    It loads the trained YOLOv8 model exactly ONCE when the FastAPI server starts,
    then runs detection on individual images on demand.

    It is intentionally kept to a single responsibility: receive an image path,
    return a list of RawDetection objects. Nothing else.

INPUT:
    A filesystem path (string or Path) to a single image file (.jpg or .png).

OUTPUT:
    A list of RawDetection dataclass objects, each containing:
        - bbox: [x1, y1, x2, y2] in integer pixel coordinates
        - confidence: float between 0.0 and 1.0

DEPENDENCIES:
    - ultralytics: the official YOLOv8 Python library by Ultralytics Inc.
    - pathlib: Python standard library, for safe file path handling.
    - dataclasses: Python standard library, for clean structured data.
    - logging: Python standard library, for printing status messages.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

# Set up a named logger for this module.
# Messages will appear in the uvicorn console prefixed with "detection.detector".
logger = logging.getLogger("detection.detector")

# ── Constants ────────────────────────────────────────────────────────────────

# This is where the trained model weights live after training Cell 6 in the notebook.
# Path is relative to wherever uvicorn is started from (expected: SmartSpray/ root).
DEFAULT_WEIGHTS_PATH = Path("models/yolov8_plant_detector/best.pt")

# Minimum confidence score required to accept a detection.
# 0.25 is the YOLOv8 default. Raise this (e.g. to 0.40) if you get many false positives.
# Lower it (e.g. to 0.15) if plants are being missed.
CONFIDENCE_THRESHOLD = 0.25

# Version string stored alongside every detection so you know which model made the prediction.
MODEL_VERSION = "yolov8n-tomato-plant-v1"


# ── Data structure ────────────────────────────────────────────────────────────

@dataclass
class RawDetection:
    """
    A single plant detection from a single image.

    Attributes:
        bbox        - Bounding box as [x1, y1, x2, y2] in pixel coordinates.
                      (x1, y1) = top-left corner, (x2, y2) = bottom-right corner.
        confidence  - How certain the model is that this is a tomato plant (0.0 to 1.0).

    Why a dataclass instead of a plain dict?
        - Type hints prevent common bugs (e.g. accidentally putting confidence inside bbox)
        - Easier to add fields later without breaking existing code
        - IDE autocomplete works
    """
    bbox: list[int]       # [x1, y1, x2, y2]
    confidence: float


# ── Main detector class ───────────────────────────────────────────────────────

class PlantDetector:
    """
    Loads a YOLOv8 model once and exposes a detect() method.

    Design decisions:
        - The model is loaded in __init__(), meaning it's loaded once when the
          first PlantDetector instance is created, and stays in memory.
        - We use a module-level _instance variable below to ensure only one
          PlantDetector is created across the entire FastAPI process.
        - detect() is deliberately synchronous. FastAPI can run it in a thread
          pool if async is needed later, but at FYP scale (5-10 images per survey)
          this is not necessary.
    """

    def __init__(self, weights_path: Path | None = None):
        """
        Load the YOLOv8 model from disk into memory.

        Args:
            weights_path: Path to the best.pt file.

        Raises:
            FileNotFoundError: if best.pt does not exist at the given path.
            RuntimeError: if the model file is found but cannot be loaded.
        """
        if weights_path is None:
            weights_path = DEFAULT_WEIGHTS_PATH

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights_path}'.\n"
                f"You must train the model first using notebooks/m2_detection_trials.ipynb "
                f"and ensure Cell 6 (copy best.pt) has been run."
            )

        logger.info(f"Loading YOLOv8 model from: {weights_path}")

        try:
            # ultralytics.YOLO() loads the weights file and prepares the model
            # for inference. This call takes a few seconds — it happens once.
            self._model = YOLO(str(weights_path))
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model from '{weights_path}': {e}"
            ) from e

        self._weights_path = weights_path
        logger.info("Model loaded successfully. Ready for inference.")

    def detect(self, image_path: str | Path) -> list[RawDetection]:
        """
        Run YOLOv8 inference on a single image.

        Args:
            image_path: Path to the image file. Can be a string or a Path object.

        Returns:
            A list of RawDetection objects.
            Returns an empty list if no plants are detected (not an error).

        Raises:
            FileNotFoundError: if the image file does not exist.
            ValueError: if the file extension is not a supported image format.
        """
        image_path = Path(image_path)

        # ── Validate input ──────────────────────────────────────────────────
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        if image_path.suffix.lower() not in supported:
            raise ValueError(
                f"Unsupported image format '{image_path.suffix}'. "
                f"Supported: {supported}"
            )

        logger.debug(f"Running inference on: {image_path.name}")

        # ── Run inference ───────────────────────────────────────────────────
        # self._model() runs the full YOLOv8 forward pass.
        # conf=CONFIDENCE_THRESHOLD: discard any box below this confidence level.
        # verbose=False: suppress the per-image print output from ultralytics.
        results = self._model(
            str(image_path),
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        # results is always a list, one element per image.
        # Since we passed one image path, results[0] is our result.
        result = results[0]

        # ── Extract bounding boxes ──────────────────────────────────────────
        detections = []

        # result.boxes contains all detections for this image.
        # If zero plants were detected, result.boxes is empty and this loop
        # doesn't execute — we return an empty list, not an error.
        for box in result.boxes:

            # box.xyxy[0] is a tensor of shape [4]: [x1, y1, x2, y2]
            # .tolist() converts the tensor to a plain Python list of floats.
            # int() rounds each coordinate to a whole pixel number.
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            # box.conf[0] is a 1-element tensor containing the confidence score.
            # .item() converts it to a plain Python float.
            confidence = round(float(box.conf[0].item()), 4)

            detections.append(RawDetection(
                bbox=[x1, y1, x2, y2],
                confidence=confidence
            ))

        logger.debug(f"  → {len(detections)} plants detected in {image_path.name}")
        return detections

    def is_ready(self) -> bool:
        """
        Return True if the model is loaded and ready.
        Used by the /health endpoint and the test suite.
        """
        return self._model is not None

    @property
    def model_version(self) -> str:
        """Return the version string for this model."""
        return MODEL_VERSION


# ── Module-level singleton ────────────────────────────────────────────────────
#
# We want only one PlantDetector in memory no matter how many API requests come in.
# This variable holds the single shared instance.
# It starts as None and is initialised the first time get_detector() is called.
#
_instance: Optional[PlantDetector] = None


def get_detector() -> PlantDetector:
    """
    Return the shared PlantDetector instance, creating it if it doesn't exist yet.

    This is the ONLY function router.py should call to get the detector.
    It implements the "lazy singleton" pattern:
        - On the first call, the model is loaded from disk.
        - On every subsequent call, the already-loaded model is returned immediately.

    Why a singleton?
        Loading a neural network from disk takes a few seconds and uses several
        hundred MB of RAM. Doing this on every API request would make the server
        feel slow and waste memory. Loading once and reusing is the standard
        production pattern for ML inference services.

    Returns:
        The shared PlantDetector instance.

    Raises:
        FileNotFoundError: if best.pt doesn't exist (propagated from PlantDetector.__init__)
    """
    global _instance
    if _instance is None:
        _instance = PlantDetector()
    return _instance