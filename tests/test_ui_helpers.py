"""Lightweight tests for Streamlit UI helper functions."""

from io import BytesIO
from pathlib import Path

from PIL import Image

from src.config import CLASS_NAMES
from ui.app import (
    DEFECT_DESCRIPTIONS,
    list_sample_images,
    load_image_safely,
    load_latency_benchmark,
)


def test_defect_descriptions_cover_all_classes():
    """Every defect class in src.config.CLASS_NAMES should have a description."""
    assert set(DEFECT_DESCRIPTIONS.keys()) == set(CLASS_NAMES)
    assert all(desc.strip() for desc in DEFECT_DESCRIPTIONS.values())


def test_load_image_safely_valid_png():
    """Valid PNG bytes should decode to an RGB PIL image."""
    buf = BytesIO()
    Image.new("RGB", (32, 32), color="blue").save(buf, format="PNG")
    img, err = load_image_safely(buf.getvalue())
    assert err is None
    assert img is not None
    assert img.mode == "RGB"
    assert img.size == (32, 32)


def test_load_image_safely_corrupt_bytes():
    """Corrupt bytes should return (None, error_message) instead of raising."""
    img, err = load_image_safely(b"not-an-image")
    assert img is None
    assert err is not None


def test_list_sample_images(tmp_path: Path):
    """list_sample_images should return only supported image files sorted by name."""
    (tmp_path / "b.png").write_bytes(b"png")
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    result = list_sample_images(tmp_path)
    assert [p.name for p in result] == ["a.jpg", "b.png"]


def test_list_sample_images_missing_dir(tmp_path: Path):
    """Missing samples directory should return an empty list."""
    assert list_sample_images(tmp_path / "nonexistent") == []


def test_load_latency_benchmark_missing_returns_empty(tmp_path: Path):
    """Missing benchmark JSON should return an empty dict."""
    assert load_latency_benchmark(tmp_path / "missing.json") == {}
