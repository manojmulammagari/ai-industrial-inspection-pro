"""Tests for configuration and artifact loading."""

from pathlib import Path

from src.config import (
    CLASS_NAMES,
    DEFAULT_CLASS_NAMES,
    NUM_CLASSES,
    load_class_names,
    load_metrics,
)


def test_class_names_loaded():
    """Class names list should contain all 10 GC10-DET defect classes."""
    assert NUM_CLASSES == 10
    assert len(CLASS_NAMES) == 10
    assert set(CLASS_NAMES) == set(DEFAULT_CLASS_NAMES)


def test_load_class_names_fallback(tmp_path: Path):
    """Missing class_names.json should fall back to DEFAULT_CLASS_NAMES."""
    missing = tmp_path / "missing.json"
    assert load_class_names(missing) == DEFAULT_CLASS_NAMES


def test_load_metrics_returns_dict():
    """Metrics JSON should load as a dict with test_accuracy and test_macro_f1."""
    metrics = load_metrics()
    assert isinstance(metrics, dict)
    assert "test_accuracy" in metrics
    assert "test_macro_f1" in metrics


def test_load_metrics_missing_returns_empty(tmp_path: Path):
    """Missing metrics.json should return an empty dict."""
    assert load_metrics(tmp_path / "missing.json") == {}
