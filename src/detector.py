
"""Haar Cascade face detector built on OpenCV."""

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import (
    DEFAULT_MIN_NEIGHBORS,
    DEFAULT_MIN_SIZE,
    DEFAULT_SCALE_FACTOR,
)
from .preprocessing import to_grayscale


logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]


class HaarFaceDetector:
    """Detect frontal faces with OpenCV's bundled Haar Cascade XML."""

    def __init__(
        self,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
        min_size: tuple = DEFAULT_MIN_SIZE,
        cascade_path: str | None = None,
    ) -> None:

        if scale_factor <= 1.0:
            raise ValueError("scale_factor must be greater than 1.0.")

        if min_neighbors < 0:
            raise ValueError("min_neighbors cannot be negative.")

        path = Path(cascade_path) if cascade_path else (
            Path(cv2.data.haarcascades)
            / "haarcascade_frontalface_default.xml"
        )

        self.classifier = cv2.CascadeClassifier(str(path))

        if self.classifier.empty():
            logger.error("Failed to load Haar Cascade classifier: %s", path)
            raise FileNotFoundError(
                f"Could not load Haar Cascade classifier: {path}"
            )

        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_size = tuple(min_size)

        logger.info("Haar Cascade face detector initialized successfully.")

    def detect(self, image: np.ndarray) -> list[Box]:
        """Detect faces and return their bounding boxes."""

        gray = to_grayscale(image)

        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

        boxes = [
            tuple(int(v) for v in box)
            for box in faces
        ]

        # Debug level avoids flooding logs during webcam streaming.
        logger.debug("Face detection completed. Faces detected: %d", len(boxes))

        return boxes
