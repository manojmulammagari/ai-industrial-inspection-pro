# AI Industrial Inspection — Steel Surface Defect Detection

> **🚀 Live Demo:** [ai-industrial-inspection-pro-hyxn5qngbhsjcrmcgrqryv.streamlit.app](https://ai-industrial-inspection-pro-hyxn5qngbhsjcrmcgrqryv.streamlit.app/)

Production-ready computer vision application for classifying steel surface defects into **10 defect categories** (GC10-DET), powered by **EfficientNet-B0**, **ONNX Runtime (CPU)**, and **Streamlit**.

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B.svg)](https://ai-industrial-inspection-pro-hyxn5qngbhsjcrmcgrqryv.streamlit.app/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.19-purple.svg)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

---

## Key Features

- **Single Image Inspection**: Upload any steel surface image — or pick from **6 bundled sample images** in `assets/samples/` — to get the predicted defect class, plain-English industrial description, Top-3 Plotly confidence chart, and a confidence-based QC triage decision.
- **Batch Inspection**: Upload up to 20 images at once with per-file error handling (corrupt files are skipped without crashing the batch), summary metric cards, a Plotly QC distribution chart, and one-click CSV export.
- **Model & Evaluation Dashboard**: View verified test metrics, a PyTorch CPU vs ONNX Runtime CPU latency comparison chart, Grad-CAM explainability samples, a failure case gallery, and a concise **Model Card & Known Limitations** panel.
- **Lightweight CPU Deployment**: Pure ONNX Runtime CPU inference (`15.33 MB` model, no PyTorch or FastAPI required at runtime) with GitHub Actions CI (`ruff` + `pytest` + Docker build).

---

## Overview

- **Training & Export**: EfficientNet-B0 trained on the GC10-DET dataset (2,312 images, 10 classes) with `WeightedRandomSampler` and Focal Loss to address a 21:1 class imbalance, exported to ONNX.
- **Standalone Inference (`src/`)**: CPU-optimized ONNX Runtime inference (`< 512 MB` RAM footprint) with ImageNet preprocessing and a three-tier Quality Control (QC) confidence gate.
- **Interactive Dashboard (`ui/app.py`)**: Ready for one-click deployment on **Streamlit Community Cloud**, featuring Single Image inspection (with Top-3 Plotly confidence chart), Batch Inspection with CSV export, and a Model & Evaluation tab displaying test metrics and Grad-CAM / failure galleries.
- **Containerization & CI/CD**: Non-root `Dockerfile` and GitHub Actions CI (`ruff` + `pytest` + Docker build).

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                  Streamlit App (ui/app.py)               │
│   Single Image  │  Batch Inspection  │  Model & Eval     │
└────────────────────────────┬─────────────────────────────┘
                             │  @st.cache_resource
                             ▼
┌──────────────────────────────────────────────────────────┐
│             Inference Engine (src/inference.py)          │
│   PIL -> 224x224 RGB -> ImageNet Norm -> ONNX CPU        │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│           model_artifacts/best_model.onnx                │
│                   (EfficientNet-B0)                      │
└──────────────────────────────────────────────────────────┘
```

### Quality Control (QC) Gate

| Decision | Condition (default `0.70`) | Meaning |
|---|---|---|
| `AUTO-PASS` | `confidence >= 0.70` | High-confidence classification |
| `MANUAL REVIEW` | `0.35 <= confidence < 0.70` | Flagged for human inspector review |
| `REJECT` | `confidence < 0.35` | Low-confidence / ambiguous sample |

---

## Model & Benchmark Metrics

Evaluated on the GC10-DET test split (see `model_artifacts/metrics.json` and `colab_outputs/latency_benchmark.json`):

| Metric | Value |
|---|---|
| Architecture | `efficientnet_b0` |
| Input Tensor | `[1, 3, 224, 224]` (RGB, ImageNet normalized) |
| Test Accuracy | `70.03%` |
| Test Macro F1 | `62.77%` |
| Test Weighted F1 | `68.94%` |
| Test Macro Precision | `64.33%` |
| Test Macro Recall | `64.16%` |
| Test Macro PR-AUC | `67.04%` |
| ONNX CPU Latency (p50 / p95) | `15.23 ms` / `22.98 ms` (2.79× faster than PyTorch CPU) |
| ONNX Model Size | `15.33 MB` |

**Supported Defect Classes (10):** `crescent_gap`, `crease`, `inclusion`, `oil_spot`, `punching_hole`, `rolled_pit`, `silk_spot`, `waist folding`, `water_spot`, `welding_line`.

---

## Repository Structure

```
.
├── .github/workflows/ci.yml   # GitHub Actions: ruff lint, pytest, Docker build
├── src/
│   ├── __init__.py
│   ├── config.py              # Settings & JSON artifact loaders
│   └── inference.py           # ONNX Runtime session, preprocessing, QC gate
├── ui/
│   └── app.py                 # Standalone Streamlit application
├── tests/
│   ├── test_config.py         # Config & artifact loader tests
│   └── test_preprocessing.py  # Preprocessing, inference & QC gate tests
├── model_artifacts/
│   ├── best_model.onnx        # Exported EfficientNet-B0 ONNX model
│   ├── class_names.json       # Ordered defect class labels
│   ├── metrics.json           # Evaluation metrics
│   └── threshold.json         # Default QC thresholds
├── assets/
│   └── samples/               # 6 bundled sample images for one-click testing
├── colab_outputs/             # Grad-CAM, failure gallery & latency benchmark
├── notebooks/                 # Training & data engineering notebook
├── tests/
│   ├── test_config.py         # Config & artifact loader tests
│   ├── test_preprocessing.py  # Preprocessing, inference & QC gate tests
│   └── test_ui_helpers.py     # UI helper & safe image loading tests
├── Dockerfile                 # Non-root Streamlit container
├── requirements.txt           # Root dependencies (Streamlit Cloud ready)
├── .gitattributes             # Marks notebooks as vendored
├── .env.example               # Environment variable template
└── .dockerignore
```

---

## Quick Start

### 1. Model Artifact

`model_artifacts/best_model.onnx` is included in this repository so Streamlit Community Cloud works out of the box. Replace it anytime to deploy a retrained model.

### 2. Run Locally

```bash
pip install -r requirements.txt
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser.

### 3. Run with Docker

```bash
docker build -t ai-industrial-inspection .
docker run -p 8501:8501 -v "$(pwd)/model_artifacts:/app/model_artifacts" ai-industrial-inspection
```

### 4. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [share.streamlit.io](https://share.streamlit.io/), select your repo and branch (`main`).
3. Set **Main file path** to `ui/app.py` (dependencies are automatically installed from root `requirements.txt`).

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `model_artifacts/best_model.onnx` | Path to ONNX model file |
| `CLASS_NAMES_PATH` | `model_artifacts/class_names.json` | Path to class label JSON |
| `METRICS_PATH` | `model_artifacts/metrics.json` | Path to evaluation metrics JSON |
| `CONFIDENCE_THRESHOLD` | `0.70` | Default `AUTO-PASS` confidence cutoff |
| `MAX_BATCH_SIZE` | `20` | Maximum images per batch inspection |

---

## Testing & Linting

```bash
pip install -r requirements.txt pytest ruff
ruff check src/ tests/ ui/
python -m pytest tests/ -v
```
