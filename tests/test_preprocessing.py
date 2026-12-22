"""Tests for ONNX preprocessing, postprocessing, and inference helpers."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from src.config import settings
from src.inference import (
    determine_pass_fail,
    get_top_k,
    predict_batch,
    predict_single,
    preprocess_image,
    softmax,
)


def _mock_session(num_classes: int = 10) -> MagicMock:
    """Create a mock ONNX InferenceSession returning deterministic logits."""
    session = MagicMock()
    mock_input = MagicMock()
    mock_input.name = "input"
    session.get_inputs.return_value = [mock_input]

    logits = np.zeros((1, num_classes), dtype=np.float32)
    logits[0, 0] = 5.0
    session.run.return_value = [logits]
    return session


def test_preprocess_image_shape():
    """Preprocessed image should have shape [1, 3, 224, 224] and float32 dtype."""
    image = Image.new("RGB", (100, 100), color="red")
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_preprocess_image_grayscale_to_rgb():
    """Grayscale image should be converted to RGB (3 channels)."""
    image = Image.new("L", (100, 100), color=128)
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocess_image_values_in_range():
    """Preprocessed values should be within ImageNet-normalized bounds."""
    image = Image.new("RGB", (224, 224), color="white")
    tensor = preprocess_image(image)
    assert tensor.min() >= -3.0
    assert tensor.max() <= 3.0


def test_softmax_sums_to_one():
    """Softmax probabilities should sum to 1.0 along the class axis."""
    logits = np.array([[2.0, 1.0, 0.1]], dtype=np.float32)
    probs = softmax(logits)
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]


def test_get_top_k_ordering():
    """get_top_k should return indices and probabilities sorted descending."""
    probs = np.array([[0.1, 0.6, 0.05, 0.25]], dtype=np.float32)
    top_3 = get_top_k(probs, k=3)
    assert [idx for idx, _ in top_3] == [1, 3, 0]


def test_determine_pass_fail_tiers():
    """QC gate should return AUTO-PASS, MANUAL REVIEW, or REJECT."""
    assert determine_pass_fail(0.85, threshold=0.70) == "AUTO-PASS"
    assert determine_pass_fail(0.50, threshold=0.70) == "MANUAL REVIEW"
    assert determine_pass_fail(0.20, threshold=0.70) == "REJECT"


def test_predict_single_with_mock_session():
    """predict_single should return top prediction, top_3, latency, and QC gate."""
    image = Image.new("RGB", (224, 224), color="gray")
    result = predict_single(image, session=_mock_session(), threshold=0.70)
    assert result["pass_fail"] == "AUTO-PASS"
    assert len(result["top_3"]) == 3
    assert result["latency_ms"] >= 0.0


def test_predict_batch_rejects_oversized_batch():
    """predict_batch should raise ValueError when exceeding max_batch_size."""
    images = [Image.new("RGB", (64, 64)) for _ in range(settings.max_batch_size + 1)]
    with pytest.raises(ValueError, match="exceeds max"):
        predict_batch(images, session=_mock_session())
