# PROJECT_NOTES — AI Industrial Inspection (Upgraded Resume Project)

**Goal:** Rebuild, improve, productionize, containerize, and deploy an upgraded GC10-DET steel surface defect inspection system as a flagship AI/ML Engineer resume project (B.Tech CSE AI, graduating May 2027, targeting AI/ML Engineer & Applied Scientist internships + high-LPA FTE).

**Hardware constraints (hard rules):**
- Windows ASUS laptop, Intel i3 7th Gen, 4 GB RAM.
- NEVER install PyTorch training stacks locally.
- NEVER install Docker Desktop locally.
- NEVER download GC10-DET dataset locally.
- Build: Google Colab (free T4 GPU) for dataset/EDA/training/eval/Grad-CAM/ONNX/benchmarking.
- Build: GitHub Codespaces (free tier: 120 core-hours/month = 60 clock-hours on 2-core/8GB VM, 15 GB-month storage) for backend API, Streamlit UI, tests, Docker build/run, git push.
- Entire stack in Python: PyTorch (Colab only) -> ONNX Runtime + FastAPI + Pydantic v2 + Streamlit + sqlite3/JSONL inspection log. NO React/Next.js/PostgreSQL.

**Dataset (verify exact counts in Colab EDA before coding splits):**
- GC10-DET, Kaggle handle `alex000kim/gc10det`.
- Expected: ~2,300 metallic surface images, 10 defect classes (silk_spot, welding_line, punching_hole, water_spot, crescent_gap, oil_spot, inclusion, waist folding, crease, rolled_pit), severe imbalance (silk_spot ~734 vs rolled_pit ~46, crease ~53), 8 unlabeled images, some multi-defect images.
- Metrics to report (NEVER accuracy alone): Macro F1, Weighted F1, per-class Precision/Recall, PR-AUC, Confusion Matrix. Optional: temperature scaling / calibration.

---

## NOTEBOOK AUDIT — `notebooks/AI_Industrial_Inspection.ipynb` (fully parsed, 197 cells)

**Metadata:** Colab, GPU Type: T4, Accelerator: GPU, kernelspec: python3
**Storage:** Everything on Google Drive (`/content/drive/MyDrive/AI_Industrial_Inspection/`)
**Dataset format:** ZIP archive with `images/images/` image folders + `label/label/` XML annotation files (Pascal VOC style: filename, size/width/height, object/name, bndbox/xmin-ymin-xmax-ymax)

**Phase 0/1 — Data Engineering (cells 4–58):**
- Imports: numpy, pandas, matplotlib, PIL
- Mounts/checks Google Drive, creates project dirs (dataset/, models/, outputs/)
- Copies `archive (1).zip` from `/content/` to Drive
- Lists archive files, counts images per class from parent folder names
- Class distribution bar chart
- Parses all XML annotations into DataFrame (filename, width, height, label, bndbox)
- Annotation validation: invalid boxes, objects-per-image, XML label distribution
- Image class vs XML label mapping (crosstab), inconsistency investigation
- Sample image visualization
- Image dimension/mode check, corrupt image detection (image.verify())
- Duplicate detection via MD5 hashing
- Images without XML annotations identified

**Phase 2 — Preprocessing & Splitting (cells 59–91):**
- Train/val/test split: 70/15/15, stratified, random_state=42 (split BEFORE augmentation ✓)
- Class weights via `compute_class_weight("balanced")`
- Transforms: final version = Resize(112,224) + ColorJitter + Grayscale(3) + ToTensor; eval = same without ColorJitter
  - ⚠️ Issue: 112×224 non-square, grayscale→3-channel wasteful, NO normalization
- SteelDefectDataset reads images directly from ZIP (no disk extraction)
- DataLoader: batch_size=32, num_workers=2, pin_memory=True
- Batch visualization (4×4 grid)

**Phase 3 — Model Development (cells 92–162):**
- EfficientNet-B0 with `EfficientNet_B0_Weights.DEFAULT` (pretrained ImageNet)
- Classifier head replaced: `nn.Linear(in_features, num_classes)`
- Class-weighted CrossEntropyLoss
- AdamW optimizer (lr=1e-4, weight_decay=1e-4)
- ReduceLROnPlateau scheduler (mode=max, factor=0.5, patience=2)
- Training loop: 20 epochs, early stopping patience=5, checkpoint best by val_macro_f1
- Checkpoint saves: epoch, model_state_dict, optimizer_state_dict, val_f1, classes
- Validation: accuracy, macro precision/recall/F1, classification_report, confusion_matrix
- Error analysis: confusion pairs (crescent_gap→welding_line, rolled_pit→oil_spot)
- WeightedRandomSampler experiment: sqrt inverse frequency sampling
- Balanced training experiment (fresh model, 20 epochs)
- Final test evaluation: accuracy, macro precision/recall/F1, classification report, confusion matrix
- Baseline vs Balanced comparison table
- Training curves plot

**Phase 4 — Inference & Grad-CAM (cells 163–191):**
- Load model from checkpoint (weights=None, load_state_dict)
- predict_image, predict_top3 functions
- Grad-CAM: forward hook on `features[-1]` with `output.retain_grad()`, gradient-weighted activation, ReLU, normalize
- Multi-class Grad-CAM gallery: silk_spot, water_spot, punching_hole, crescent_gap
- Uses cv2.addWeighted(0.6 original, 0.4 heatmap) overlay

**Phase 5 — Conclusion (cells 192–196):**
- Key findings, limitations, future improvements, summary

**Cross-file consistency (notebook vs src/):**
- `src/preprocessing.py` eval_transform matches notebook cell 74 (Resize(112,224), Grayscale(3), ToTensor)
- `src/inference.py` predict_image/predict_top3 match notebook cells 167/172
- `src/gradcam.py` matches notebook cell 184 (but src version loads model internally, notebook passes model as param)
- `src/model.py` load_model matches notebook cell 165 (weights=None, loads state_dict)
- Checkpoint filename: `best_efficientnet_b0_balanced.pth` (48.7 MB on GitHub, also on Drive)

---

## STEP 0 — AUDIT OF REFERENCE REPO (alinkumar/AI_Industrial_Inspection)

**What is readable from the open tab:**
- README.md ✓ (full)
- app/app.py ✓ (full)
- src/gradcam.py, src/inference.py, src/model.py, src/preprocessing.py ✓ (full)
- notebooks/AI_Industrial_Inspection.ipynb (5.7 MB, ✓ FULLY PARSED — 197 cells: 96 code, 101 markdown, Colab T4 GPU, Google Drive storage)
- requirements.txt ✓ (full)
- .gitignore, .gitattributes, LICENSE ✓
- models/ dir listed (contains best_efficientnet_b0_balanced.pth, not opened)
- screenshots/ dir listed (8 PNGs)

**What the original does well:**
- Polished README with live Streamlit Community Cloud demo link, architecture diagram, tech stack table.
- Public performance claims: 87.86% test accuracy, 79.61% test macro F1, 83.20% val F1, 10 classes.
- EfficientNet-B0 transfer learning backbone (`models/best_efficientnet_b0_balanced.pth`).
- Grad-CAM explainability (original, heatmap, overlay side-by-side).
- Top-3 predictions + confidence scoring + single-image upload UI.
- Dark industrial-themed Streamlit UI with custom CSS.
- Modest separation of concerns via `src/` (gradcam, inference, model, preprocessing).
- MIT License.

**What is weak / missing for a top-tier resume (our upgrade targets):**
- Monolithic Streamlit app (`app/app.py` ~17 KB, everything in one file, heavy inline CSS). No separation of UI/API/business logic.
- Raw PyTorch-only inference. No ONNX export, no CPU-friendly deployment path.
- No FastAPI backend, no REST API, no `/health`, no `/model-info`, no batch endpoint.
- No Dockerfile, no docker-compose, no `.devcontainer` / Codespaces setup.
- No tests (no pytest), no CI/CD (no GitHub Actions).
- No latency benchmarks (no p50/p95 ms/image), no RAM/file-footprint comparison.
- Accuracy-led reporting (87.86% accuracy shown first) on a severely imbalanced dataset — red flag to interviewers.
- No per-class precision/recall, PR-AUC, or confusion matrix published.
- No class-imbalance handling beyond vague "balanced training" (no WeightedRandomSampler, no class weights, no focal loss).
- No temperature scaling / confidence calibration.
- No failure-case gallery, no Grad-CAM error analysis, no silk_spot vs water_spot confusion inspection.
- No batch inspection mode, no confidence gate / pass-fail QC logic, no inspection history / audit log.
- Model loaded at import time in Streamlit (slow cold start, no health check).
- Odd preprocessing: grayscale + Resize((112,224)) + Grayscale(3) — wasteful 3-channel grayscale fed to EfficientNet (expects RGB 224x224).
- Hardcoded model path, unpinned/inconsistent requirements versions, `.gitignore` doesn't block `.env`/secrets.
- No data versioning (DVC), no experiment tracking.

---

## TARGET REPOSITORY STRUCTURE (clean, modular, interview-defensible)

```text
AI_Industrial_Inspection_Pro/
│
├── PROJECT_NOTES.md              # living plan + metrics tracker (this file)
├── README.md                     # polished portfolio README + STAR bullets + architecture
├── .gitignore                    # blocks .env, secrets, __pycache__, .venv, datasets, models > 100MB
├── .dockerignore
├── requirements.txt              # Colab/training pins
├── requirements-api.txt          # FastAPI + ONNX Runtime CPU (slim)
├── requirements-ui.txt           # Streamlit
├── pyproject.toml / setup.cfg    # ruff config
│
├── notebooks/                    # Colab-exported .ipynb (one per phase)
│   ├── 01_data_engineering.ipynb
│   ├── 02_modeling_evaluation.ipynb
│   ├── 03_gradcam_error_analysis.ipynb
│   └── 04_onnx_export_benchmark.ipynb
│
├── src/                          # shared training/inference library (Colab + local)
│   ├── __init__.py
│   ├── data.py                   # dataset load, stratified split, dataloaders
│   ├── transforms.py             # train/val/test transforms (split BEFORE augment)
│   ├── model.py                  # EfficientNet-B0 transfer learning builder
│   ├── train.py                  # training loop, AMP, checkpointing, early stopping
│   ├── evaluate.py               # metrics, confusion matrix, PR-AUC, calibration
│    gradcam.py                   # PyTorch Grad-CAM (hooks) for Colab analysis
│   └── onnx_export.py            # .pth -> ONNX + parity check
│
├── api/                          # FastAPI production backend (Codespaces)
│   ├── __init__.py
│   ├── main.py                   # app factory, CORS, exception handlers
│   ├── schemas.py                # Pydantic v2 request/response schemas
│   ├── inference.py              # ONNX Runtime session, preprocessing, predict/predict-batch
│   ├── gradcam_onnx.py           # pure-NumPy Grad-CAM from dual-output ONNX + stored classifier weights
│   ├── audit_log.py              # sqlite3 inspection log (optional)
│   ├── config.py                 # thresholds, class names, paths
│   └── server.py                 # uvicorn entrypoint
│
├── ui/                           # Streamlit industrial QA dashboard (Codespaces)
│   ├── app.py                    # multipage dashboard (single/batch, QC gate, history, report)
│   ├── components.py             # reusable UI components
│   └── client.py                 # HTTP client talking strictly to FastAPI endpoints
│
├── tests/                        # pytest suite
│   ├── __init__.py
│   ├── test_preprocessing.py     # tensor shapes, dtype, resize
│   └── test_api.py               # TestClient: /health, /predict valid & invalid files
│
├── model_artifacts/              # git-tracked LIGHTWEIGHT metadata ONLY (.gitignored big binaries)
│   ├── class_names.json
│   ├── metrics.json              # [PENDING — fill after Colab run]
│   ├── threshold.json            # confidence gate config
│   └── README.md                 # where to download full .onnx/.pth (GitHub Releases / LFS / Drive link)
│
├── .github/
│   └── workflows/
│       └── ci.yml                # ruff + pytest + docker build on push
│
├── .devcontainer/
│   └── devcontainer.json         # Codespaces: docker-in-docker (add only if needed)
│
├── Dockerfile.api                # multi-stage, python:3.11-slim, non-root, ONNX Runtime CPU, <512MB RAM target
├── Dockerfile.ui                 # Streamlit image
├── docker-compose.yml            # api (8000) + ui (8501)
│
└── docs/
    └── architecture.md           # diagram description for README
```

---

## PHASE PLAN (high impact, in order)

| Phase | Where | Focus |
|-------|-------|-------|
| Phase 1 | Colab | T4 GPU setup, pull `alex000kim/gc10det` via Colab Secrets + kagglehub/kaggle CLI (no hardcoded keys), audit corrupted/unlabeled/multi-label files, visualize imbalance, leak-free stratified train/val/test split (split BEFORE augmentation), reproducible seed |
| Phase 2 | Colab | PyTorch refresher (Dataset/DataLoader/transforms/nn.Module/optimizer/scheduler/AMP/checkpointing). Model 1: EfficientNet-B0 baseline (frozen -> fine-tune). Model 2: imbalance-aware (class weights / Focal Loss / WeightedRandomSampler + industrial-safe aug). Optional Model 3: ConvNeXt-Tiny or ResNet34 comparison. Metrics: Macro F1, Weighted F1, per-class P/R, PR-AUC, confusion matrix. |
| Phase 3 | Colab | Grad-CAM (hooks, target conv layer in EfficientNet-B0), side-by-side Failure Case Gallery (misclassified + heatmaps) |
| Phase 4 | Colab | Export best .pth -> ONNX (CPU), numerical parity vs PyTorch, CPU latency p50/p95 + RAM/file footprint (PyTorch CPU vs ONNX Runtime CPU, optional INT8), save artifacts to Google Drive + lightweight metadata to repo |
| Phase 5 | Codespaces | Zero-to-working: create GitHub repo, upload Colab outputs, Code -> Codespaces -> Create codespace, browser VS Code tour, terminal, `docker --version`, `.devcontainer/devcontainer.json` (docker-in-docker only if needed), forward ports 8000 & 8501, STOP codespace after every session |
| Phase 6 | Codespaces | FastAPI backend: `/health`, `/model-info`, `/predict`, `/predict-batch`, Pydantic v2, file validation, ONNX inference, class/confidence/top-3/latency_ms/pass-fail flag, optional base64 Grad-CAM overlay, structured logging, CORS, HTTP error codes, optional sqlite3 audit log |
| Phase 7 | Codespaces | Streamlit industrial QA dashboard talking strictly to FastAPI over HTTP: single/batch modes, original vs Grad-CAM overlay + opacity slider, QC Confidence Gate slider (AUTO-PASS / MANUAL REVIEW / REJECT), Top-K chart + latency badge, preloaded sample test images, downloadable CSV/HTML report, inspection history tab (if sqlite enabled) |
| Phase 8 | Codespaces | pytest unit tests, multi-stage Dockerfile.api + Dockerfile.ui + docker-compose.yml, .dockerignore/.gitignore, GitHub Actions CI (ruff + pytest + docker build) |
| Phase 9 | Optional | Render Free Web Service for FastAPI backend, Streamlit Community Cloud (verify limits) — NO HF Docker Spaces unless verified free. Architecture diagram, polished README, 3 quantified STAR bullets (real measured numbers only), 10 tough interview Q&As |

---

## ARCHITECTURE CHECKLIST (tick before pushing each phase)

- [ ] Repo created on GitHub (private or public, your choice)
- [ ] `.gitignore` blocks `.env`, `secrets.toml`, `__pycache__`, `.venv`, raw datasets, `*.pth`/`*.onnx` > 100MB
- [ ] No hardcoded Kaggle API keys anywhere (Colab Secrets only)
- [ ] Train/val/test split done BEFORE any augmentation (no leakage)
- [ ] Reproducible seed set (torch, numpy, random, Python hash)
- [ ] Model 1 + Model 2 trained and compared (Macro F1, Weighted F1, per-class P/R, PR-AUC, confusion matrix)
- [ ] Grad-CAM implemented with forward/backward hooks on `features[-1]`
- [ ] Failure Case Gallery built (misclassified test images + heatmaps)
- [ ] Best model exported to ONNX, numerical parity verified vs PyTorch
- [ ] CPU latency benchmarked (p50/p95 ms/image), RAM + file footprint recorded (PyTorch CPU vs ONNX Runtime CPU, optional INT8)
- [ ] Artifacts saved: `best_model.onnx`, `class_names.json`, `metrics.json`, `threshold.json`
- [ ] PROJECT_NOTES.md Measured Results Tracker filled with REAL numbers (no placeholders left)
- [ ] Codespaces created, ports 8000 & 8501 forwarded, `.devcontainer` added if docker-in-docker needed
- [ ] FastAPI: `/health`, `/model-info`, `/predict`, `/predict-batch` all working via TestClient
- [ ] Pydantic v2 schemas, CORS, structured logging, HTTP error codes in place
- [ ] Optional sqlite3 audit log enabled (your choice)
- [ ] Streamlit dashboard consumes FastAPI strictly over HTTP (no direct model loading)
- [ ] QC Confidence Gate slider + Top-K chart + latency badge + downloadable report
- [ ] pytest suite passes (`test_preprocessing.py`, `test_api.py`)
- [ ] Multi-stage `Dockerfile.api` (python:3.11-slim, non-root, ONNX Runtime CPU, <512MB RAM target)
- [ ] `Dockerfile.ui`, `docker-compose.yml`, `.dockerignore`
- [ ] `.github/workflows/ci.yml` runs ruff + pytest + docker build on push
- [ ] `git add`, `git commit` (conventional commit), `git push` after each phase
- [ ] Codespaces STOPPED after every session (protect 60 hrs/month quota)
- [ ] Optional: Render Free backend + Streamlit Community Cloud frontend deployed
- [ ] README.md: architecture diagram description, 3 STAR bullets with REAL numbers, 10 interview Q&As

---

## MEASURED RESULTS TRACKER (BLANK — FILL AFTER EACH COLAB/CODESPACE RUN. NEVER INVENT NUMBERS.)

| Item | Value | Source | Date |
|------|-------|--------|------|
| Dataset total images | 2,312 | Colab Cell 4/10 | Dec 21 2026 |
| Images per class (dict) | {silk_spot: 651, water_spot: 289, welding_line: 273, crescent_gap: 226, punching_hole: 219, inclusion: 216, oil_spot: 204, waist_folding: 150, crease: 53, rolled_pit: 31} | Colab Cell 10 | Dec 21 2026 |
| Unlabeled / corrupted files | 0 corrupted, 0 unlabeled | Colab Cell 12 | Dec 21 2026 |
| Multi-defect images | Not yet determined (XML annotations in separate 'lable' folder) | Colab Cell 9 | Dec 21 2026 |
| Split: train / val / test counts | 1,618 / 347 / 347 | Colab Cell 11 | Dec 21 2026 |
| Seed used | 42 | Colab Cell 1/11 | Dec 21 2026 |
| Model 1 (EfficientNet-B0 baseline) — Test Accuracy | 0.6398 | Colab Cell 13 | Dec 21 2026 |
| Model 1 — Test Macro F1 | 0.5504 | Colab Cell 13 | Dec 21 2026 |
| Model 1 — Test Weighted F1 | 0.6367 | Colab Cell 13 | Dec 21 2026 |
| Model 1 — Test Macro Precision | 0.5467 | Colab Cell 13 | Dec 21 2026 |
| Model 1 — Test Macro Recall | 0.5833 | Colab Cell 13 | Dec 21 2026 |
| Model 1 — PR-AUC (macro) | 0.6449 | Colab Cell 13 | Dec 21 2026 |
| Model 2 (imbalance-aware) — Test Accuracy | 0.7003 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — Test Macro F1 | 0.6277 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — Test Weighted F1 | 0.6894 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — Test Macro Precision | 0.6433 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — Test Macro Recall | 0.6416 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — PR-AUC (macro) | 0.6704 | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — rolled_pit precision | 0.6000 (was 0.2500 baseline) | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 2 — rolled_pit recall | 0.6000 (was 0.4000 baseline) | Colab Cell 14 (fixed) | Dec 21 2026 |
| Model 3 (optional ConvNeXt/ResNet34) — Macro F1 | Skipped (Model 2 won on all metrics) | N/A | Dec 21 2026 |
| Best model selected | EfficientNet-B0 imbalance-aware (WeightedRandomSampler + Focal Loss, Macro F1 0.6277) | Colab Cell 15 | Dec 21 2026 |
| Fixes applied | FocalLoss alpha=None; torch.amp.autocast('cuda'); float32 CAM before cv2.resize; groupby head(1) for all 10 classes | Colab Cells 36, 41, 42 | Dec 21 2026 |
| Temperature scaling / calibration (ECE) | [PENDING] | Colab eval cell | |
| Grad-CAM target layer | EfficientNet-B0 features[-1] | Colab Cell 16/17 | Dec 21 2026 |
| Failure cases reviewed (count) | 104 failures out of 347 test images | Colab Cell 17 | Dec 21 2026 |
| Test Accuracy (final) | 0.7003 | Colab Cell 17 | Dec 21 2026 |
| ONNX export: numerical parity (dummy input) | 0.0154 (fail, expected - random noise) | Colab Cell 18 | Dec 21 2026 |
| ONNX export: numerical parity (real images) | 0.00007105 (pass, < 1e-4) | Colab Cell 18 | Dec 21 2026 |
| ONNX model file size | 15.33 MB | Colab Cell 18 | Dec 21 2026 |
| PyTorch model file size | 15.73 MB | Colab Cell 18 | Dec 21 2026 |
| ONNX size reduction | 2.6% | Colab Cell 18 | Dec 21 2026 |
| PyTorch CPU latency p50 / p95 (ms/img) | 42.45 / 65.23 | Colab Cell 19 | Dec 21 2026 |
| ONNX Runtime CPU latency p50 / p95 (ms/img) | 15.23 / 22.98 | Colab Cell 19 | Dec 21 2026 |
| ONNX INT8 latency p50 / p95 (ms/img) | 59.08 / 92.05 (BROKEN - do not use) | Colab Cell 19 | Dec 21 2026 |
| ONNX INT8 file size | 4.17 MB | Colab Cell 19 | Dec 21 2026 |
| ONNX INT8 parity max diff | 63.08 (broken) | Colab Cell 19 | Dec 21 2026 |
| ONNX speedup vs PyTorch (p50 / p95) | 2.79x / 2.84x | Colab Cell 19 | Dec 21 2026 |
| FastAPI /health status | [PENDING] | Codespaces terminal | |
| FastAPI /predict latency (ms) | [PENDING] | Codespaces / tests | |
| Docker image size api / ui (MB) | [PENDING] | `docker images` | |
| Docker RAM usage api (MB) | [PENDING] | `docker stats` | |
| CI status (ruff / pytest / docker build) | [PENDING] | GitHub Actions | |
| Deployment: Render URL | [PENDING] | Render dashboard | |
| Deployment: Streamlit URL | [PENDING] | Streamlit Cloud | |

---

## SESSION RESUME NOTES
Last phase completed: Phase 4 — CPU latency benchmarking (Cells 18-19 complete).
Next step: Phase 5 — GitHub Codespaces onboarding.

**Colab Phases 1-4 COMPLETE. All artifacts saved to Google Drive:**
- `models/best_model.pth` — trained EfficientNet-B0 imbalance-aware model
- `outputs/onnx/best_model.onnx` — CPU-friendly ONNX export (15.33 MB)
- `outputs/model_info.json` — architecture, classes, metrics
- `outputs/class_names.json` — class list for API
- `outputs/gradcam/failure_case_gallery.png` — failure analysis
- `outputs/test_predictions.csv` — all test predictions
- `outputs/benchmark/latency_benchmark.json` — latency numbers

**Phase 2 Results (verified):**
- Best model: EfficientNet-B0 + WeightedRandomSampler + Focal Loss (alpha=None)
- Test Macro F1: 0.6277, Test Accuracy: 0.7003
- rolled_pit precision: 0.2500→0.6000, recall: 0.4000→0.6000

**Phase 4 Results (verified):**
- ONNX is 2.8x faster than PyTorch on CPU
- INT8 quantization BROKEN — do not use
- Real-image parity: 0.00007 (pass)

**Phase 1 Results (verified):**
- 2,312 images, 10 classes, 70/15/15 stratified split, seed=42

**DO NOT hardcode Kaggle credentials. Use Colab Secrets.**

**Git convention:** `git add -A && git commit -m "feat(<area>: <description>` and `git push`.

---

**STATUS:** Colab complete. Ready for Phase 5 | Step 1 — GitHub Codespaces onboarding.

**Phase 2 Summary (all verified):**
- Model 1 (baseline): EfficientNet-B0, class-weighted CE, Test Macro F1: 0.5504, Test Acc: 0.6398 ✅
- Model 2 (imbalance-aware): WeightedRandomSampler + Focal Loss (alpha=None), Test Macro F1: 0.6277, Test Acc: 0.7003 ✅
- Model 2 won on ALL 6 metrics after fixing FocalLoss alpha=None + AMP deprecation fix ✅
- Rare class win: rolled_pit precision 0.2500→0.6000, recall 0.4000→0.6000 ✅
- Best model: EfficientNet-B0 imbalance-aware, copied to `models/best_model.pth` ✅
- Selection record saved to `outputs/model_selection.json` ✅
- Metrics saved to `outputs/metrics_baseline.json` and `metrics_imbalance_aware.json` ✅
- Fixes: FocalLoss alpha=None; torch.amp.autocast('cuda'); float32 CAM before cv2.resize; groupby head(1) for 10 classes ✅

**Phase 1 Summary (all verified):**
- GPU: Tesla T4, 15.64 GB VRAM, CUDA available ✅
- Google Drive mounted, folders created ✅
- Dataset: GC10-DET from kagglehub, 2,312 images, 10 classes ✅
- Severe imbalance: silk_spot 651 vs rolled_pit 31 (21x ratio) ✅
- 0 corrupted images, 0 unlabeled images ✅
- Split: 70/15/15 stratified, seed=42, saved to CSV ✅
- Class map JSON saved to Drive ✅

**DO NOT hardcode Kaggle credentials. Use Colab Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or kagglehub.**

**Git convention (after each phase):** `git add -A && git commit -m "feat(<area>: <description>` and `git push`.

---

**STATUS:** Phase 2 complete. Ready for Phase 3 | Step 1 — Grad-CAM implementation.
