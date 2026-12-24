"""Orchestrates preprocessing, face detection, and annotation."""
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_BOX_COLOR, DEFAULT_BOX_THICKNESS
from .detector import HaarFaceDetector
from .preprocessing import validate_image
from .visualization import annotate_faces

Box = tuple[int, int, int, int]


@dataclass
class DetectionResult:
    image: np.ndarray
    detections: list[Box]

    @property
    def num_faces(self) -> int:
        return len(self.detections)


class FaceDetectionPipeline:
    """Reusable image-in/image-out face detection workflow."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        box_color: tuple[int, int, int] = DEFAULT_BOX_COLOR,
        box_thickness: int = DEFAULT_BOX_THICKNESS,
    ) -> None:
        self.detector = HaarFaceDetector(
            scale_factor=scale_factor,
            min_neighbors=min_neighbors,
        )
        self.box_color = box_color
        self.box_thickness = box_thickness

    def process(self, image: np.ndarray) -> DetectionResult:
        validate_image(image)
        boxes = self.detector.detect(image)
        annotated = annotate_faces(
            image, boxes, color=self.box_color, thickness=self.box_thickness
        )
        return DetectionResult(image=annotated, detections=boxes)
