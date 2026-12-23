"""Standalone Streamlit UI for Steel Surface Defect Inspection (ONNX Runtime)."""

import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Ensure repo root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, NUM_CLASSES, load_metrics, settings
from src.inference import (
    load_onnx_session,
    predict_batch,
    predict_single,
)

STATUS_COLORS = {
    "AUTO-PASS": "#16a34a",
    "MANUAL REVIEW": "#d97706",
    "REJECT": "#dc2626",
}

STATUS_BG_COLORS = {
    "AUTO-PASS": "rgba(22, 163, 74, 0.12)",
    "MANUAL REVIEW": "rgba(217, 119, 6, 0.12)",
    "REJECT": "rgba(220, 38, 38, 0.12)",
}

QC_GATE_EXPLANATIONS = {
    "AUTO-PASS": "High confidence → automated defect routing (no human review required).",
    "MANUAL REVIEW": "Moderate confidence → route to human QA inspection.",
    "REJECT": "Low confidence → flag as uncertain / re-capture image.",
}

DEFECT_DESCRIPTIONS: dict[str, str] = {
    "crescent_gap": "Curved notch or half-moon void along the edge or interior of the strip.",
    "crease": "Sharp linear fold or ridge formed during rolling or coiling.",
    "inclusion": "Non-metallic foreign particle embedded in the steel surface.",
    "oil_spot": "Dark, low-contrast stain caused by residual lubricant on the sheet.",
    "punching_hole": "Missing circular or irregular cutout punched through the metal.",
    "rolled_pit": "Shallow indentation or cavity pressed into the surface by rollers.",
    "silk_spot": "Fine, streak-like or mottled discoloration running along the rolling direction.",
    "waist folding": "Symmetric folding defect near the center/edges from uneven tension.",
    "water_spot": "Light-to-moderate drying mark or faint stain from residual cooling water.",
    "welding_line": "Visible seam or transition band where two steel coils were joined.",
}

SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LATENCY_BENCHMARK_PATH = PROJECT_ROOT / "colab_outputs" / "latency_benchmark.json"


def load_image_safely(raw_bytes: bytes) -> tuple[Image.Image | None, str | None]:
    """Decode raw bytes into an RGB PIL image, catching corrupt or invalid files."""
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            return img.convert("RGB"), None
    except (UnidentifiedImageError, OSError) as exc:
        return None, str(exc)


def list_sample_images(samples_dir: Path | None = None) -> list[Path]:
    """Return sorted supported image files inside assets/samples/ if present."""
    directory = samples_dir if samples_dir is not None else SAMPLES_DIR
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def load_latency_benchmark(path: Path | None = None) -> dict[str, Any]:
    """Load saved PyTorch vs ONNX latency benchmark JSON if available."""
    resolved = path if path is not None else LATENCY_BENCHMARK_PATH
    if not resolved.exists():
        return {}
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

st.set_page_config(
    page_title="AI Industrial Inspection",
    page_icon="🏭",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading ONNX model...")
def get_cached_session() -> tuple[Any | None, str | None]:
    """Load and cache the ONNX Runtime session once across reruns."""
    try:
        return load_onnx_session(settings.model_path), None
    except FileNotFoundError as exc:
        return None, str(exc)
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"Failed to load ONNX model: {exc}"


def render_top3_chart(top_3: list[dict[str, Any]]) -> go.Figure:
    """Create a horizontal bar chart of Top-3 class probabilities."""
    ordered = list(reversed(top_3))
    fig = go.Figure(
        go.Bar(
            x=[item["confidence"] * 100 for item in ordered],
            y=[item["class_name"] for item in ordered],
            orientation="h",
            text=[f"{item['confidence']:.1%}" for item in ordered],
            textposition="auto",
            marker_color=["#94a3b8", "#64748b", "#2563eb"][-len(ordered) :],
        )
    )
    fig.update_layout(
        height=220,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis={"title": "Confidence (%)", "range": [0, 100]},
        yaxis={"title": ""},
    )
    return fig


def render_qc_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Create a bar chart showing counts per QC decision tier."""
    tiers = ["AUTO-PASS", "MANUAL REVIEW", "REJECT"]
    counts = [int((df["QC Decision"] == tier).sum()) for tier in tiers]
    fig = go.Figure(
        go.Bar(
            x=tiers,
            y=counts,
            text=counts,
            textposition="auto",
            marker_color=[STATUS_COLORS[t] for t in tiers],
        )
    )
    fig.update_layout(
        title="QC Decision Distribution",
        height=260,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        xaxis={"title": ""},
        yaxis={"title": "Images", "dtick": 1},
    )
    return fig


def render_latency_chart(benchmark: dict[str, Any]) -> go.Figure | None:
    """Create a grouped bar chart comparing PyTorch CPU vs ONNX CPU latency."""
    pt = benchmark.get("pytorch_cpu")
    onnx = benchmark.get("onnx_cpu")
    if not pt or not onnx:
        return None
    if not all(k in pt and k in onnx for k in ("p50_ms", "p95_ms")):
        return None

    fig = go.Figure(
        data=[
            go.Bar(
                name="PyTorch CPU",
                x=["p50 Latency", "p95 Latency"],
                y=[pt["p50_ms"], pt["p95_ms"]],
                text=[f"{pt['p50_ms']:.1f} ms", f"{pt['p95_ms']:.1f} ms"],
                textposition="auto",
                marker_color="#64748b",
            ),
            go.Bar(
                name="ONNX Runtime CPU",
                x=["p50 Latency", "p95 Latency"],
                y=[onnx["p50_ms"], onnx["p95_ms"]],
                text=[f"{onnx['p50_ms']:.1f} ms", f"{onnx['p95_ms']:.1f} ms"],
                textposition="auto",
                marker_color="#2563eb",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="CPU Inference Latency: PyTorch vs ONNX Runtime",
        height=300,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        yaxis={"title": "Latency (ms)"},
    )
    return fig


def render_single_mode(session: Any | None, threshold: float) -> None:
    """Render Single Image inspection view."""
    st.subheader("Single Image Inspection")

    sample_files = list_sample_images()
    selected_sample: Path | None = None
    with st.expander("Try a Sample Image", expanded=bool(sample_files)):
        if sample_files:
            sample_map = {p.name: p for p in sample_files}
            choice = st.selectbox(
                "Pick a bundled sample image",
                options=["— None —", *sample_map.keys()],
            )
            if choice != "— None —":
                selected_sample = sample_map[choice]
        else:
            st.caption(
                "No sample images found in `assets/samples/` yet. "
                "Drop `.jpg`/`.png` files there to enable one-click testing."
            )

    uploaded_file = st.file_uploader(
        "Upload a steel surface image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Supported formats: JPG, PNG, BMP, TIFF",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        image_name = uploaded_file.name
    elif selected_sample is not None:
        raw_bytes = selected_sample.read_bytes()
        image_name = selected_sample.name
    else:
        st.info("Upload an image above (or pick a sample) to run ONNX defect classification.")
        return

    image, img_error = load_image_safely(raw_bytes)
    if image is None:
        st.error(f"Could not open `{image_name}` as a valid image: {img_error}")
        return

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("**Input Image**")
        st.image(image, use_container_width=True)
        st.caption(f"File: `{image_name}` | Size: {image.size[0]}×{image.size[1]}")

    with col2:
        if session is None:
            st.warning(
                f"Model file `{settings.model_path}` not found. "
                "Place `best_model.onnx` in `model_artifacts/` to run inference."
            )
            return

        with st.spinner("Running ONNX inference..."):
            result = predict_single(image, session=session, threshold=threshold)

        gate = result["pass_fail"]
        color = STATUS_COLORS.get(gate, "#dc2626")
        bg_color = STATUS_BG_COLORS.get(gate, "rgba(220, 38, 38, 0.12)")
        gate_note = QC_GATE_EXPLANATIONS.get(gate, "")
        defect_name = result["predicted_class"]
        defect_desc = DEFECT_DESCRIPTIONS.get(defect_name, "")

        st.markdown(
            f"""
            <div style="padding:1rem 1.25rem;border-radius:0.6rem;
                        border:2px solid {color};background-color:{bg_color};">
                <div style="font-size:0.8rem;color:{color};font-weight:700;
                            letter-spacing:0.04em;">
                    QC DECISION · CONFIDENCE TRIAGE
                </div>
                <h2 style="color:{color};margin:0.15rem 0 0.25rem 0;">{gate}</h2>
                <p style="font-size:0.88rem;margin:0 0 0.7rem 0;opacity:0.9;">
                    {gate_note}<br>
                    <span style="font-size:0.8rem;opacity:0.8;">
                        Note: GC10-DET contains 10 defect classes (no &ldquo;defect-free&rdquo; class),
                        so this gate triages by prediction confidence.
                    </span>
                </p>
                <p style="margin:0.2rem 0;">
                    <strong>Predicted Defect:</strong>
                    <code>{defect_name}</code>
                </p>
                <p style="font-size:0.85rem;margin:0.1rem 0 0.5rem 0;opacity:0.85;">
                    {defect_desc}
                </p>
                <p style="margin:0.2rem 0;">
                    <strong>Confidence:</strong> {result['confidence']:.2%}
                </p>
                <p style="margin:0.2rem 0;">
                    <strong>CPU Latency:</strong> {result['latency_ms']} ms
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Top 3 Predictions**")
        st.plotly_chart(
            render_top3_chart(result["top_3"]),
            use_container_width=True,
        )


def render_batch_mode(session: Any | None, threshold: float) -> None:
    """Render Batch Inspection view."""
    st.subheader("Batch Inspection")
    uploaded_files = st.file_uploader(
        f"Upload up to {settings.max_batch_size} steel surface images",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info("Select multiple images to inspect them in a single batch.")
        return

    if len(uploaded_files) > settings.max_batch_size:
        st.error(
            f"Selected {len(uploaded_files)} images, which exceeds "
            f"the max batch size of {settings.max_batch_size}."
        )
        return

    st.info(f"Ready to inspect **{len(uploaded_files)}** image(s).")
    if not st.button("Run Batch Inspection", type="primary"):
        return

    if session is None:
        st.warning(
            f"Model file `{settings.model_path}` not found. "
            "Place `best_model.onnx` in `model_artifacts/` to run inference."
        )
        return

    valid_files = []
    images: list[Image.Image] = []
    skipped: list[tuple[str, str]] = []
    for f in uploaded_files:
        img, err = load_image_safely(f.getvalue())
        if img is None:
            skipped.append((f.name, err or "Invalid image"))
        else:
            valid_files.append(f)
            images.append(img)

    if skipped:
        skipped_list = ", ".join(f"`{name}`" for name, _ in skipped)
        st.warning(f"Skipped {len(skipped)} invalid/corrupt file(s): {skipped_list}")

    if not images:
        st.error("No valid images remained to inspect.")
        return

    with st.spinner(f"Running ONNX inference on {len(images)} images..."):
        results = predict_batch(images, session=session, threshold=threshold)

    rows = [
        {
            "Filename": file.name,
            "Predicted Class": res["predicted_class"],
            "Confidence": round(float(res["confidence"]) * 100, 2),
            "QC Decision": res["pass_fail"],
            "Latency (ms)": res["latency_ms"],
        }
        for file, res in zip(valid_files, results)
    ]
    df = pd.DataFrame(rows)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUTO-PASS", int((df["QC Decision"] == "AUTO-PASS").sum()))
    col2.metric("MANUAL REVIEW", int((df["QC Decision"] == "MANUAL REVIEW").sum()))
    col3.metric("REJECT", int((df["QC Decision"] == "REJECT").sum()))
    col4.metric("Avg Latency", f"{df['Latency (ms)'].mean():.1f} ms")

    st.plotly_chart(render_qc_distribution_chart(df), use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        label="Download Results CSV",
        data=df.to_csv(index=False),
        file_name="inspection_results.csv",
        mime="text/csv",
    )


def render_evaluation_mode(metrics: dict[str, Any]) -> None:
    """Render model metrics and saved Colab evaluation visuals."""
    st.subheader("Model & Evaluation Summary")

    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0):.2%}")
        c2.metric("Macro F1", f"{metrics.get('test_macro_f1', 0):.2%}")
        c3.metric("Weighted F1", f"{metrics.get('test_weighted_f1', 0):.2%}")
        c4.metric("Macro PR-AUC", f"{metrics.get('test_pr_auc_macro', 0):.2%}")

    benchmark = load_latency_benchmark()
    latency_fig = render_latency_chart(benchmark)
    if latency_fig is not None:
        st.plotly_chart(latency_fig, use_container_width=True)
        speedup = benchmark.get("speedup_p50")
        if speedup is not None:
            st.caption(
                f"Measured on CPU ({benchmark.get('num_images_benchmark', '—')} images, "
                f"{benchmark.get('num_iterations', '—')} iterations): "
                f"ONNX Runtime is **{speedup:.2f}× faster** at p50 latency than PyTorch CPU."
            )

    st.markdown("**Supported Defect Classes (10)**")
    st.write(", ".join(f"`{name}`" for name in CLASS_NAMES))

    gradcam_path = PROJECT_ROOT / "colab_outputs" / "gradcam_samples.png"
    gallery_path = PROJECT_ROOT / "colab_outputs" / "failure_case_gallery.png"

    st.markdown("**Grad-CAM Explainability Samples**")
    if gradcam_path.exists():
        st.image(str(gradcam_path), use_container_width=True)
        st.caption(
            "Highlighted regions show where EfficientNet-B0 focused when predicting each defect. "
            "Check that attention aligns with the actual defect rather than background texture."
        )
    else:
        st.info("`colab_outputs/gradcam_samples.png` not found. Add it to display Grad-CAM samples.")

    st.markdown("**Test Set Failure Case Gallery**")
    if gallery_path.exists():
        st.image(str(gallery_path), use_container_width=True)
        st.caption(
            "Misclassified test samples reveal where low-contrast stains or overlapping defects "
            "trigger confusion between visually similar classes."
        )
    else:
        st.info("`colab_outputs/failure_case_gallery.png` not found. Add it to display failure cases.")

    with st.expander("Known Limitations & Model Card"):
        st.markdown(
            """
            - **Class imbalance (21:1):** GC10-DET is heavily skewed across its 10 defect types.
              Training used `WeightedRandomSampler` and Focal Loss to improve minority-class recall.
            - **Why Macro F1 & PR-AUC are tracked:** Overall accuracy alone can mask poor
              performance on rare defects; Macro F1 and Macro PR-AUC weight every class equally.
            - **Low-contrast visual confusion:** Faint surface marks such as `water_spot` vs
              `oil_spot` share similar grayscale intensity and texture, leading to occasional errors.
            - **Single-label vs multi-defect reality:** This classifier predicts one primary defect
              per image, whereas real steel strips can contain multiple co-occurring defects.
            - **No defect-free class:** Because GC10-DET contains only defect classes, the QC gate
              measures *prediction confidence*, not whether a sheet is free of defects.
            """
        )


def main() -> None:
    """Streamlit application entrypoint."""
    session, model_error = get_cached_session()
    metrics = load_metrics()

    # Sidebar
    st.sidebar.title("Inspection Settings")
    if session is not None:
        st.sidebar.success("ONNX Model Loaded (CPU)")
    else:
        st.sidebar.warning("ONNX Model Not Found")
        if model_error:
            st.sidebar.caption(model_error)

    threshold = st.sidebar.slider(
        "QC Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=settings.confidence_threshold,
        step=0.05,
        help=">= threshold: AUTO-PASS | >= half: MANUAL REVIEW | else: REJECT",
    )
    st.sidebar.caption(
        f"AUTO-PASS ≥ **{threshold:.0%}** · "
        f"MANUAL REVIEW ≥ **{threshold * 0.5:.0%}**"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model Info**")
    st.sidebar.write("Architecture: `efficientnet_b0`")
    st.sidebar.write(f"Classes: `{NUM_CLASSES}`")
    if metrics:
        st.sidebar.write(f"Test Accuracy: `{metrics.get('test_accuracy', 0):.2%}`")
        st.sidebar.write(f"Macro F1: `{metrics.get('test_macro_f1', 0):.2%}`")

    # Header & Tabs
    st.title("AI Industrial Inspection")
    st.caption(
        "Steel surface defect classification (GC10-DET) · "
        "EfficientNet-B0 + ONNX Runtime CPU"
    )

    tab_single, tab_batch, tab_eval = st.tabs(
        ["Single Image", "Batch Inspection", "Model & Evaluation"]
    )
    with tab_single:
        render_single_mode(session, threshold)
    with tab_batch:
        render_batch_mode(session, threshold)
    with tab_eval:
        render_evaluation_mode(metrics)


if __name__ == "__main__":
    main()
