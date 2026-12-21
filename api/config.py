# API configuration - loads settings from .env file

import json
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseSettings, SettingsConfigDict

# Load .env file if it exists
load_dotenv()


class Settings(BaseSettings):
    """App settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Model settings
    model_path: str = os.getenv("MODEL_PATH", "model_artifacts/best_model.onnx")
    class_names_path: str = os.getenv(
        "CLASS_NAMES_PATH", "model_artifacts/class_names.json"
    )
    confidence_threshold: float = float(
        os.getenv("CONFIDENCE_THRESHOLD", "0.70")
    )

    # API settings
    api_title: str = "AI Industrial Inspection API"
    api_version: str = "1.0.0"
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    # CORS
    cors_origins: List[str] = ["*"]

    # Batch limits
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "10"))


settings = Settings()


# Load class names from JSON file
def load_class_names() -> List[str]:
    """Load defect class names from JSON file."""
    path = Path(settings.class_names_path)
    if not path.exists():
        # Fallback: hardcoded GC10-DET class names
        return [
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
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


CLASS_NAMES = load_class_names()
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

print(f"Loaded {NUM_CLASSES} classes: {CLASS_NAMES}")
