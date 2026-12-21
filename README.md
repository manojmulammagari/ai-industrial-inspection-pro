# 🏭 AI Industrial Inspection — Steel Surface Defect Detection

**End-to-end deep learning system for classifying steel surface defects into 10 categories, with ONNX Runtime inference, FastAPI backend, Streamlit UI, Docker containerization, and GitHub Actions CI.**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.19-purple)](https://onnxruntime.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.37-red)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 🎯 Project Overview

Steel surface defect inspection system that classifies images from the **GC10-DET dataset** into 10 defect categories. Built as a production-ready MLOps pipeline: Colab (T4 GPU) for training → ONNX export for CPU inference → FastAPI backend → Streamlit frontend → Docker → Render/Streamlit Cloud deployment.

**Tech Stack:** PyTorch (training only) → ONNX Runtime (inference) → FastAPI + Pydantic v2 → Streamlit → Docker → GitHub Actions CI

---

## 📊 Performance Metrics (Measured on GC10-DET Test Set)

| Metric | Value |
|--------|-------|
| Test Accuracy | 70.03% |
| Test Macro F1 | 62.77% |
| Test Weighted F1 | 68.94% |
| Test Macro Precision | 64.33% |
| Test Macro Recall | 64.16% |
| Test PR-AUC (macro) | 67.04% |
| Inference Latency (ONNX CPU p50) | 15.23 ms/image |
| Inference Latency (ONNX CPU p95) | 22.98 ms/image |
| Model File Size (ONNX) | 15.33 MB |
| RAM Footprint | < 512 MB |

**Class Imbalance Handled:** silk_spot (651 images) vs rolled_pit (31 images) — 21:1 ratio. WeightedRandomSampler + Focal Loss improved rolled_pit precision from 0.25 → 0.60 and recall from 0.40 → 0.60.

---

## 🏗️ Architecture

```
┌─────────────────┐      HTTP/REST      ┌──────────────────┐
│   Streamlit UI  │ ◄─────────────────► │   FastAPI API    │
│   (Port 8501)   │                     │   (Port 8000)    │
└─────────────────┘                     └────────┬─────────┘
                                                 │
                                                 ▼
                                      ┌──────────────────┐
                                      │  ONNX Runtime    │
                                      │  (CPU Inference) │
                                      └────────┬─────────┘
                                               │
                                               ▼
                                      ┌──────────────────┐
                                      │ best_model.onnx  │
                                      │ (EfficientNet-B0)│
                                      └──────────────────┘
```

**Data Flow:**
1. User uploads image via Streamlit UI
2. Streamlit sends image to FastAPI `/predict` endpoint
3. FastAPI preprocesses image (resize 224×224, ImageNet normalization)
4. ONNX Runtime runs inference on `best_model.onnx`
5. FastAPI returns class, confidence, top-3, latency, pass/fail
6. Streamlit displays results with QC gate (AUTO-PASS / MANUAL REVIEW / REJECT)

---

## 📁 Repository Structure

```
AI_Industrial_Inspection/
├── api/
│   ├── __init__.py
│   ├── config.py         # Pydantic v2 settings
│   ├── schemas.py        # Request/response schemas
│   ├── inference.py      # ONNX Runtime inference
│   └── main.py           # FastAPI app (4 endpoints)
├── ui/
│   ├── app.py            # Streamlit dashboard
│   └── requirements.txt
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   └── test_api.py
├── model_artifacts/
│   ├── class_names.json      # 10 defect class names
│   ├── metrics.json          # Measured test metrics
│   └── threshold.json        # QC confidence threshold
├── notebooks/
│   └── AI_Industrial_Inspection_Phase1_DataEngineering.ipynb
├── Dockerfile.api            # FastAPI container (CPU-only)
├── Dockerfile.ui             # Streamlit container
├── docker-compose.yml        # Multi-service orchestration
├── requirements-api.txt      # API dependencies (minimal)
├── .github/workflows/ci.yml  # CI: lint + test + docker build
├── .dockerignore
├── .env.example
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### Option 1: Run locally with Docker Compose
```bash
# Clone the repo
git clone https://github.com/manojmulammagari/ai-industrial-inspection-pro.git
cd ai-industrial-inspection-pro

# Download model from Google Drive and place in model_artifacts/
# (best_model.onnx - 15 MB, see PROJECT_NOTES.md for link)

# Start both services
docker compose up --build

# API: http://localhost:8000/docs
# UI: http://localhost:8501
```

### Option 2: Run API only
```bash
pip install -r requirements-api.txt
# Place best_model.onnx in model_artifacts/
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Option 3: Run tests
```bash
pip install pytest httpx
pytest tests/ -v
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | Welcome message |
| `GET /health` | GET | Liveness + model loaded check |
| `GET /model-info` | GET | Architecture, classes, metrics |
| `POST /predict` | POST | Single image inspection |
| `POST /predict-batch` | POST | Multiple images (max 10) |
| `GET /docs` | GET | Swagger UI documentation |

**Example `/predict` response:**
```json
{
  "predicted_class": "silk_spot",
  "confidence": 0.9412,
  "top_3": [
    {"class_name": "silk_spot", "confidence": 0.9412, "rank": 1},
    {"class_name": "water_spot", "confidence": 0.0380, "rank": 2}
  ],
  "latency_ms": 15.23,
  "pass_fail": "AUTO-PASS"
}
```

---

## 🎓 Resume STAR Bullets

**Situation:** Built end-to-end steel surface defect inspection system using GC10-DET dataset (2,312 images, 10 classes, 21:1 class imbalance).

**Task:** Create production-ready ML pipeline with CPU-friendly inference, sub-512MB RAM footprint, and measurable quality control gates.

**Action:**
- Trained EfficientNet-B0 with WeightedRandomSampler + Focal Loss on Colab T4 GPU
- Exported to ONNX with numerical parity verification (max diff < 0.0001)
- Built FastAPI backend with Pydantic v2 schemas, CORS, structured logging
- Containerized with multi-stage Dockerfile, deployed via docker-compose
- Added GitHub Actions CI (ruff lint + pytest + docker build)

**Result:**
- **Test Macro F1: 62.77%** (vs 55.04% baseline — +7.7% improvement)
- **rolled_pit precision: 0.25 → 0.60** (rare class improvement)
- **ONNX inference: 15.23 ms p50 / 22.98 ms p95** (2.8× faster than PyTorch CPU)
- **Docker image runs under 512 MB RAM** — deployable on Render free tier

---

## 🧠 Interview Q&A

**Q: Why ONNX instead of PyTorch for inference?**
A: ONNX Runtime is CPU-optimized, 2.8× faster than PyTorch on CPU (15.23 ms vs 42.45 ms p50), smaller dependency footprint, and runs under 512 MB RAM — critical for free-tier deployment.

**Q: How did you handle class imbalance?**
A: WeightedRandomSampler (square-root inverse frequency) + Focal Loss (gamma=2). Rare classes like rolled_pit (31 images) got higher sampling weight, and focal loss down-graded easy examples so the model focused on hard, rare defects.

**Q: Why Macro F1 instead of Accuracy?**
A: Dataset is severely imbalanced (silk_spot 651 vs rolled_pit 31). Accuracy of 70% could mean the model just predicts the majority class. Macro F1 treats all classes equally and reveals per-class performance.

**Q: How does the QC gate work?**
A: Three-tier confidence gate: ≥70% = AUTO-PASS, 35–70% = MANUAL REVIEW, <35% = REJECT. Configurable via environment variable.

**Q: How did you verify ONNX matches PyTorch?**
A: Numerical parity test — ran same 5 test images through both frameworks, max absolute difference was 0.00007 (well under 1e-4 threshold).

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

---

**Built for AI/ML Engineer internship and new-grad applications (graduating May 2027).**
