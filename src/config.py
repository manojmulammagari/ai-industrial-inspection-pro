"""Application configuration and artifact loaders."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CLASS_NAMES: list[str] = [
    "crescent_gap",
    "crease",
    "inclusion",
    "oil_spot",
    "punching_hole",
    "rolled_pit",
    "silk_spot",
    "waist folding",
    "water_spot",
    "welding_line",
]


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    model_path: str = os.getenv("MODEL_PATH", "model_artifacts/best_model.onnx")
    class_names_path: str = os.getenv(
        "CLASS_NAMES_PATH", "model_artifacts/class_names.json"
    )
    metrics_path: str = os.getenv("METRICS_PATH", "model_artifacts/metrics.json")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "20"))


settings = Settings()


def load_class_names(path: str | Path | None = None) -> list[str]:
    """Load defect class names from JSON, falling back to defaults."""
    resolved = Path(path or settings.class_names_path)
    if not resolved.exists():
        return list(DEFAULT_CLASS_NAMES)
    return json.loads(resolved.read_text(encoding="utf-8"))


def load_metrics(path: str | Path | None = None) -> dict[str, Any]:
    """Load evaluation metrics from JSON if available."""
    resolved = Path(path or settings.metrics_path)
    if not resolved.exists():
        return {}
    return json.loads(resolved.read_text(encoding="utf-8"))


CLASS_NAMES = load_class_names()
NUM_CLASSES = len(CLASS_NAMES)
IDX_TO_CLASS = dict(enumerate(CLASS_NAMES))
