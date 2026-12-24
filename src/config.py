
"""Central configuration for the face detection application."""

from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Face detection defaults
DEFAULT_SCALE_FACTOR = 1.1
DEFAULT_MIN_NEIGHBORS = 3
DEFAULT_MIN_SIZE = (30, 30)


# Scale factor slider settings
MIN_SCALE_FACTOR = 1.01
MAX_SCALE_FACTOR = 2.0
SCALE_FACTOR_STEP = 0.01


# Minimum neighbors slider settings
MIN_NEIGHBORS = 1
MAX_NEIGHBORS = 12


# Bounding-box settings
DEFAULT_BOX_COLOR = (0, 0, 255)  # BGR red
DEFAULT_BOX_THICKNESS = 2
MIN_BOX_THICKNESS = 1
MAX_BOX_THICKNESS = 6


# Image upload and download settings
SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
DEFAULT_OUTPUT_FILENAME = "face_detection_result.png"


