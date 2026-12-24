"""Input conversion and color utility functions."""
import cv2
import numpy as np


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError("Color must be a six-character hex value, e.g. #FF0000.")
    red, green, blue = (int(value[i:i+2], 16) for i in (0, 2, 4))
    return blue, green, red


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("No image data was provided.")
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image
