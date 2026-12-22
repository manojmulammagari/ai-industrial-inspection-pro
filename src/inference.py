"""ONNX Runtime preprocessing, inference, and QC gating."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.config import IDX_TO_CLASS, settings

# Model input & ImageNet normalization constants
INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MANUAL_REVIEW_RATIO = 0.5  # Manual review starts at half the auto-pass threshold


def load_onnx_session(model_path: str | Path | None = None) -> ort.InferenceSession:
    """Load an ONNX Runtime CPU session from disk."""
    resolved = Path(model_path or settings.model_path)
    if not resolved.exists():
        raise FileNotFoundError(f"ONNX model not found at: {resolved}")
    return ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an ImageNet-normalized NCHW float32 tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    resized = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def get_top_k(probabilities: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Return top-k (class_idx, probability) pairs sorted descending."""
    probs = probabilities[0]
    top_indices = np.argsort(probs)[::-1][:k]
    return [(int(idx), float(probs[idx])) for idx in top_indices]


def determine_pass_fail(
    confidence: float, threshold: float | None = None
) -> str:
    """Apply three-tier QC confidence gate."""
    cutoff = settings.confidence_threshold if threshold is None else threshold
    if confidence >= cutoff:
        return "AUTO-PASS"
    if confidence >= cutoff * MANUAL_REVIEW_RATIO:
        return "MANUAL REVIEW"
    return "REJECT"


def predict_single(
    image: Image.Image,
    session: ort.InferenceSession,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run ONNX inference on a single PIL image."""
    input_name = session.get_inputs()[0].name
    input_tensor = preprocess_image(image)

    start_time = time.perf_counter()
    outputs = session.run(None, {input_name: input_tensor})
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    probabilities = softmax(outputs[0])
    top_k = get_top_k(probabilities, k=min(3, len(IDX_TO_CLASS)))
    top_idx, top_confidence = top_k[0]

    top_3 = [
        {
            "class_name": IDX_TO_CLASS[idx],
            "confidence": conf,
            "rank": rank + 1,
        }
        for rank, (idx, conf) in enumerate(top_k)
    ]

    return {
        "predicted_class": IDX_TO_CLASS[top_idx],
        "confidence": top_confidence,
        "top_3": top_3,
        "latency_ms": round(latency_ms, 2),
        "pass_fail": determine_pass_fail(top_confidence, threshold=threshold),
    }


def predict_batch(
    images: list[Image.Image],
    session: ort.InferenceSession,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Run ONNX inference on a batch of images."""
    if len(images) > settings.max_batch_size:
        raise ValueError(
            f"Batch size {len(images)} exceeds max {settings.max_batch_size}"
        )
    return [
        predict_single(img, session=session, threshold=threshold) for img in images
    ]
