# FastAPI application - backend API for defect inspection

import json
import logging
import sys
from io import BytesIO
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from PIL import Image

from api.config import settings, CLASS_NAMES, NUM_CLASSES, load_class_names
from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    PredictBatchResponse,
    ErrorResponse,
)
from api.inference import (
    load_onnx_model,
    get_session,
    predict_single,
    predict_batch,
    _model_loaded,
)

# Structured logging
logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ai-industrial-inspection")

# FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="GC10-DET Steel Surface Defect Inspection API",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup - load ONNX model
@app.on_event("startup")
async def startup_event():
    """Load ONNX model when API starts."""
    logger.info("Starting AI Industrial Inspection API...")
    try:
        load_onnx_model(settings.model_path)
        logger.info("ONNX model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load ONNX model: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down AI Industrial Inspection API...")


# Dependency: ensure model is loaded
def require_model():
    """Check that ONNX model is loaded before processing requests."""
    if not _model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service unavailable.",
        )
    return get_session()


# Custom exception handlers
@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="validation_error",
            message=str(exc),
            status_code=422,
        ).model_dump(),
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error="value_error",
            message=str(exc),
            status_code=400,
        ).model_dump(),
    )


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(request: Request, exc: FileNotFoundError):
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(
            error="model_not_found",
            message=str(exc),
            status_code=503,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_server_error",
            message="An unexpected error occurred",
            status_code=500,
        ).model_dump(),
    )


# Allowed image extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_FILE_SIZE_MB = 5


def validate_image_file(file: UploadFile) -> None:
    """Check that uploaded file has an allowed image extension."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )


# Endpoints
@app.get("/", response_model=dict)
async def root():
    """Root endpoint - welcome message."""
    return {
        "service": settings.api_title,
        "version": settings.api_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """GET /health - check if service and model are running."""
    return HealthResponse(
        status="healthy" if _model_loaded else "unhealthy",
        model_loaded=_model_loaded,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    """GET /model-info - model architecture, classes, and test metrics."""
    metrics_path = Path("model_artifacts/metrics.json")
    test_accuracy = None
    test_macro_f1 = None
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        test_accuracy = metrics.get("test_accuracy")
        test_macro_f1 = metrics.get("test_macro_f1")

    return ModelInfoResponse(
        architecture="efficientnet_b0",
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
        input_size=[224, 224],
        input_channels=3,
        onnx_file=Path(settings.model_path).name,
        test_accuracy=test_accuracy,
        test_macro_f1=test_macro_f1,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="Steel surface inspection image"),
    return_gradcam: bool = False,
    session=Depends(require_model),
):
    """POST /predict - inspect a single image.

    Validates file type/size, runs ONNX inference,
    returns class, confidence, top-3 predictions, latency, pass/fail.
    """
    validate_image_file(file)

    # Read file content
    contents = await file.read()

    # Check file size
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)",
        )

    # Open image
    try:
        image = Image.open(BytesIO(contents))
        image.verify()
        image = Image.open(BytesIO(contents))
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file: {str(e)}",
        )

    # Run inference
    try:
        result = predict_single(image, return_gradcam=return_gradcam)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}",
        )

    return PredictResponse(**result)


@app.post("/predict-batch", response_model=PredictBatchResponse)
async def predict_batch_endpoint(
    files: List[UploadFile] = File(..., description="Multiple inspection images"),
    session=Depends(require_model),
):
    """POST /predict-batch - inspect multiple images (capped by max_batch_size)."""
    if len(files) > settings.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(files)} exceeds max {settings.max_batch_size}",
        )

    # Validate all files
    for file in files:
        validate_image_file(file)

    # Read and open all images
    images = []
    filenames = []
    for file in files:
        contents = await file.read()
        size_mb = len(contents) / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"File '{file.filename}' too large: {size_mb:.1f}MB",
            )

        try:
            image = Image.open(BytesIO(contents))
            image.verify()
            image = Image.open(BytesIO(contents))
            images.append(image)
            filenames.append(file.filename)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image '{file.filename}': {str(e)}",
            )

    # Run batch inference
    try:
        results = predict_batch(images)
    except Exception as e:
        logger.error(f"Batch inference error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch inference failed: {str(e)}",
        )

    # Build response
    batch_results = []
    total_latency = 0.0
    for filename, result in zip(filenames, results):
        batch_results.append(
            {
                "filename": filename,
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "pass_fail": result["pass_fail"],
            }
        )
        total_latency += result["latency_ms"]

    return PredictBatchResponse(
        results=batch_results,
        total_count=len(batch_results),
        total_latency_ms=round(total_latency, 2),
    )


# Run with uvicorn if executed directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )
