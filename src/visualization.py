"""Drawing and image serialization helpers."""
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np

from .preprocessing import validate_image


def annotate_faces(
    image: np.ndarray,
    boxes: Iterable[Tuple[int, int, int, int]],
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    validate_image(image)
    if thickness < 1:
        raise ValueError("thickness must be at least 1.")
    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    elif output.shape[2] == 4:
        output = cv2.cvtColor(output, cv2.COLOR_BGRA2BGR)

    for x, y, width, height in boxes:
        cv2.rectangle(output, (x, y), (x + width, y + height), color, thickness)
    return output


def save_image(image: np.ndarray, destination: str | Path) -> Path:
    validate_image(image)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image to {path}")
    return path
