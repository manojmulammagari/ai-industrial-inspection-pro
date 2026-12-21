from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict


# -----------------------------------------------------------
# Health endpoint
# -----------------------------------------------------------
class HealthResponse(BaseModel):
    """GET /health response — liveness and model status."""

    model_config = ConfigDict(json_schema_extra={"example": {"status": "healthy", "model_loaded": True}})

    status: str = Field(..., description="Service health status")
    model_loaded: bool = Field(..., description="Whether the ONNX model is loaded and ready")


# -----------------------------------------------------------
# Model info endpoint
# -----------------------------------------------------------
class ModelInfoResponse(BaseModel):
    """GET /model-info response — architecture, classes, metrics."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "architecture": "efficientnet_b0",
        "num_classes": 10,
        "class_names": ["crease", "crescent_gap", "inclusion", "oil_spot", "punching_hole",
                        "rolled_pit", "silk_spot", "waist folding", "water_spot", "welding_line"],
        "input_size": [224, 224],
        "input_channels": 3,
        "onnx_file": "best_model.onnx",
        "test_accuracy": 0.7003,
        "test_macro_f1": 0.6277
    }})

    architecture: str = Field(..., description="Model architecture name")
    num_classes: int = Field(..., ge=1, description="Number of defect classes")
    class_names: List[str] = Field(..., description="List of defect class names")
    input_size: List[int] = Field(..., description="Model input image size [height, width]")
    input_channels: int = Field(..., ge=1, description="Number of input image channels")
    onnx_file: str = Field(..., description="ONNX model filename")
    test_accuracy: Optional[float] = Field(None, ge=0.0, le=1.0, description="Test set accuracy")
    test_macro_f1: Optional[float] = Field(None, ge=0.0, le=1.0, description="Test set macro F1")


# -----------------------------------------------------------
# Predict endpoint — single image
# -----------------------------------------------------------
class PredictionResult(BaseModel):
    """Single prediction result inside /predict response."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "class_name": "silk_spot",
        "confidence": 0.9412,
        "rank": 1
    }})

    class_name: str = Field(..., description="Predicted defect class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence (0-1)")
    rank: int = Field(..., ge=1, description="Rank order (1 = top prediction)")


class PredictResponse(BaseModel):
    """POST /predict response — class, confidence, top-3, latency, pass/fail."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "predicted_class": "silk_spot",
        "confidence": 0.9412,
        "top_3": [
            {"class_name": "silk_spot", "confidence": 0.9412, "rank": 1},
            {"class_name": "water_spot", "confidence": 0.0380, "rank": 2},
            {"class_name": "oil_spot", "confidence": 0.0150, "rank": 3}
        ],
        "latency_ms": 15.23,
        "pass_fail": "AUTO-PASS",
        "gradcam_overlay_base64": null
    }})

    predicted_class: str = Field(..., description="Top predicted defect class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top prediction confidence")
    top_3: List[PredictionResult] = Field(..., description="Top 3 predictions with confidence")
    latency_ms: float = Field(..., ge=0.0, description="Inference latency in milliseconds")
    pass_fail: str = Field(..., description="QC gate: AUTO-PASS / MANUAL REVIEW / REJECT")
    gradcam_overlay_base64: Optional[str] = Field(
        None, description="Base64-encoded Grad-CAM heatmap overlay (optional)"
    )


# -----------------------------------------------------------
# Predict batch endpoint
# -----------------------------------------------------------
class PredictBatchItem(BaseModel):
    """Single item in batch prediction response."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "filename": "img_01_425503800_00017.jpg",
        "predicted_class": "welding_line",
        "confidence": 0.8696,
        "pass_fail": "AUTO-PASS"
    }})

    filename: str = Field(..., description="Original filename")
    predicted_class: str = Field(..., description="Predicted defect class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    pass_fail: str = Field(..., description="QC gate result")


class PredictBatchResponse(BaseModel):
    """POST /predict-batch response — list of predictions."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "results": [
            {"filename": "img_01.jpg", "predicted_class": "welding_line", "confidence": 0.8696, "pass_fail": "AUTO-PASS"},
            {"filename": "img_02.jpg", "predicted_class": "silk_spot", "confidence": 0.9412, "pass_fail": "AUTO-PASS"}
        ],
        "total_count": 2,
        "total_latency_ms": 30.46
    }})

    results: List[PredictBatchItem] = Field(..., description="List of batch predictions")
    total_count: int = Field(..., ge=0, description="Number of images processed")
    total_latency_ms: float = Field(..., ge=0.0, description="Total batch latency in milliseconds")


# -----------------------------------------------------------
# Error response
# -----------------------------------------------------------
class ErrorResponse(BaseModel):
    """Standard error response for 4xx/5xx errors."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "error": "invalid_file",
        "message": "Only JPG, JPEG, and PNG images are allowed",
        "status_code": 400
    }})

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    status_code: int = Field(..., ge=100, le=599, description="HTTP status code")