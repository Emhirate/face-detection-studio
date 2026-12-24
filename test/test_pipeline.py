import numpy as np
import pytest

from src.pipeline import FaceDetectionPipeline
from src.preprocessing import to_grayscale
from src.utils import hex_to_bgr


def test_grayscale_input_is_preserved():
    image = np.zeros((32, 32), dtype=np.uint8)
    assert to_grayscale(image).shape == (32, 32)


def test_pipeline_returns_result_for_blank_image():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    result = FaceDetectionPipeline().process(image)
    assert result.image.shape == image.shape
    assert result.num_faces == 0
    assert result.detections == []


def test_invalid_scale_factor_is_rejected():
    with pytest.raises(ValueError):
        FaceDetectionPipeline(scale_factor=1.0)


def test_hex_color_converts_rgb_to_bgr():
    assert hex_to_bgr("#FF0000") == (0, 0, 255)


def test_invalid_image_is_rejected():
    with pytest.raises((ValueError, TypeError)):
        FaceDetectionPipeline().process(np.array([]))


def test_float_image_is_rejected():
    image = np.zeros((100, 100,3), dtype=np.float32)

    with pytest.raises(TypeError):
        FaceDetectionPipeline().process(image)

def test_grayscale_image_is_accepted():
    image = np.zeros((100, 100), dtype=np.uint8)

    result = FaceDetectionPipeline().process(image)

    assert result.image.shape[:2] == image.shape
    assert result.image.shape[2] == 3
    assert result.num_faces == 0


def test_four_channel_image_is_accepted():
    image = np.zeros((100, 100, 4), dtype=np.uint8)
    result = FaceDetectionPipeline().process(image)
    assert result.num_faces == 0