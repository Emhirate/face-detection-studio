
"""Image validation and preprocessing helpers."""

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate that an image has a supported shape and data type."""

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("image is empty.")

    if image.ndim not in (2, 3):
        raise ValueError(
            "image must be a grayscale or color image."
        )

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(
            "color image must have 3 (BGR) or 4 (BGRA) channels."
        )

    if image.dtype != np.uint8:
        raise TypeError(
            "image must have an unsigned 8-bit integer (uint8) data type."
        )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a valid image to grayscale."""

    validate_image(image)

    if image.ndim == 2:
        return image

    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
