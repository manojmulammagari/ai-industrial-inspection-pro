import base64
import io
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from api.config import settings, CLASS_NAMES, NUM_CLASSES, IDX_TO_CLASS


# -----------------------------------------------------------
# Global ONNX session (loaded once at import time)
# -----------------------------------------------------------
_session: Optional[ort.InferenceSession] = None
_input_name: Optional[str] = None
_model_loaded: bool = False


def load_onnx_model(model_path: str = None) -> ort.InferenceSession:
    """Load the ONNX model into an InferenceSession (called once at startup)."""
    global _session, _input_name, _model_loaded

    if model_path is None:
        model_path = settings.model_path

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found at: {path}")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    _session = session
    _input_name = input_name
    _model_loaded = True

    print(f"ONNX model loaded: {path}")
    print(f"Input name: {input_name}")
    return session


def get_session() -> ort.InferenceSession:
    """Get the loaded ONNX session, loading it if necessary."""
    if _session is None:
        return load_onnx_model()
    return _session


# -----------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------
def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess a PIL image for ONNX inference.

    Steps:
    1. Convert to RGB
    2. Resize to 224x224
    3. Convert to numpy array (HWC format)
    4. Normalize with ImageNet mean/std
    5. Transpose to CHW format
    6. Add batch dimension -> NCHW
    """
    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize
    image = image.resize((224, 224), Image.Resampling.BILINEAR)

    # To numpy array (H, W, C) with values 0-255
    img_array = np.array(image, dtype=np.float32)

    # Normalize with ImageNet mean/std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = img_array / 255.0
    img_array = (img_array - mean) / std

    # Transpose HWC -> CHW
    img_array = img_array.transpose(2, 0, 1)

    # Add batch dimension -> NCHW
    img_array = np.expand_dims(img_array, axis=0)

    return img_array.astype(np.float32)


# -----------------------------------------------------------
# Postprocessing
# -----------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    """Apply softmax to logits for probability distribution."""
    logits = logits - np.max(logits, axis=-1, keepdims=True)  # numerical stability
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def get_top_k(probabilities: np.ndarray, k: int = 3) -> List[Tuple[int, float]]:
    """Get top-k class indices and probabilities."""
    probs = probabilities[0]  # remove batch dimension
    top_indices = np.argsort(probs)[::-1][:k]
    return [(int(idx), float(probs[idx])) for idx in top_indices]


def determine_pass_fail(confidence: float, threshold: float = None) -> str:
    """Apply QC confidence gate.

    Returns:
        "AUTO-PASS" if confidence >= threshold
        "MANUAL REVIEW" if confidence >= threshold * 0.5
        "REJECT" if confidence < threshold * 0.5
    """
    if threshold is None:
        threshold = settings.confidence_threshold

    if confidence >= threshold:
        return "AUTO-PASS"
    elif confidence >= threshold * 0.5:
        return "MANUAL REVIEW"
    else:
        return "REJECT"


# -----------------------------------------------------------
# Grad-CAM (placeholder — requires dual-output ONNX from Colab)
# -----------------------------------------------------------
def generate_gradcam_overlay(
    image: Image.Image,
    predicted_class_idx: int,
    session: ort.InferenceSession = None,
) -> Optional[str]:
    """Generate Grad-CAM heatmap overlay as base64 string.

    NOTE: This requires a dual-output ONNX model (logits + last conv activations)
    exported from Colab. The current single-output ONNX doesn't support Grad-CAM.
    Returns None until dual-output export is implemented.

    Future implementation would:
    1. Load dual-output ONNX model
    2. Run forward pass to get activations and logits
    3. Compute gradients w.r.t. predicted class score
    4. Weighted sum of activations -> heatmap
    5. Overlay on original image -> base64 encode
    """
    # Placeholder: Grad-CAM not available with single-output ONNX
    # Export dual-output ONNX from Colab to enable this
    return None


# -----------------------------------------------------------
# Prediction
# -----------------------------------------------------------
def predict_single(
    image: Image.Image,
    return_gradcam: bool = False,
) -> dict:
    """Run inference on a single image.

    Args:
        image: PIL Image object
        return_gradcam: Whether to include Grad-CAM overlay (currently returns None)

    Returns:
        dict with predicted_class, confidence, top_3, latency_ms, pass_fail, gradcam_overlay_base64
    """
    session = get_session()

    # Preprocess
    input_tensor = preprocess_image(image)

    # Run inference with timing
    start_time = time.perf_counter()
    outputs = session.run(None, {_input_name: input_tensor})
    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    # Post-process
    logits = outputs[0]  # shape: [1, 10]
    probabilities = softmax(logits)  # shape: [1, 10]

    # Top prediction
    top_idx = int(np.argmax(probabilities[0]))
    top_confidence = float(probabilities[0][top_idx])
    predicted_class = IDX_TO_CLASS[top_idx]

    # Top-3
    top_k = get_top_k(probabilities, k=3)
    top_3 = [
        {
            "class_name": IDX_TO_CLASS[idx],
            "confidence": conf,
            "rank": rank + 1,
        }
        for rank, (idx, conf) in enumerate(top_k)
    ]

    # QC gate
    pass_fail = determine_pass_fail(top_confidence)

    # Grad-CAM (optional)
    gradcam_b64 = None
    if return_gradcam:
        gradcam_b64 = generate_gradcam_overlay(image, top_idx, session)

    return {
        "predicted_class": predicted_class,
        "confidence": top_confidence,
        "top_3": top_3,
        "latency_ms": round(latency_ms, 2),
        "pass_fail": pass_fail,
        "gradcam_overlay_base64": gradcam_b64,
    }


def predict_batch(
    images: List[Image.Image],
    return_gradcam: bool = False,
) -> List[dict]:
    """Run inference on multiple images (capped by max_batch_size).

    Args:
        images: List of PIL Image objects
        return_gradcam: Whether to include Grad-CAM overlay

    Returns:
        List of prediction dicts
    """
    if len(images) > settings.max_batch_size:
        raise ValueError(
            f"Batch size {len(images)} exceeds max {settings.max_batch_size}"
        )

    return [predict_single(img, return_gradcam=return_gradcam) for img in images]