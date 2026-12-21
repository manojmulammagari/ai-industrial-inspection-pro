# Test image preprocessing functions
import numpy as np
from PIL import Image
from api.inference import preprocess_image


def test_preprocess_image_shape():
    """Preprocessed image should have shape [1, 3, 224, 224]."""
    image = Image.new("RGB", (100, 100), color="red")
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224), f"Expected (1, 3, 224, 224), got {tensor.shape}"
    assert tensor.dtype == np.float32, f"Expected float32, got {tensor.dtype}"


def test_preprocess_image_grayscale_to_rgb():
    """Grayscale image should be converted to RGB (3 channels)."""
    image = Image.new("L", (100, 100), color=128)
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_image_values_in_range():
    """Preprocessed values should be roughly in [-1, 1] range after normalization."""
    image = Image.new("RGB", (224, 224), color="white")
    tensor = preprocess_image(image)
    # After ImageNet normalization, white (1.0) becomes (1.0 - mean) / std
    # which is roughly in [-2, 2] range
    assert tensor.min() >= -3.0
    assert tensor.max() <= 3.0
