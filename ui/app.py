"""Standalone Streamlit UI for Steel Surface Defect Inspection (ONNX Runtime)."""

import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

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


def render_single_mode(session: Any | None, threshold: float) -> None:
    """Render Single Image inspection view."""
    st.subheader("Single Image Inspection")
    uploaded_file = st.file_uploader(
        "Upload a steel surface image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Supported formats: JPG, PNG, BMP, TIFF",
    )
    if uploaded_file is None:
        st.info("Upload an image above to run ONNX defect classification.")
        return

    image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("**Input Image**")
        st.image(image, use_container_width=True)
        st.caption(f"File: `{uploaded_file.name}` | Size: {image.size[0]}×{image.size[1]}")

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

        st.markdown(
            f"""
            <div style="padding:1rem 1.25rem;border-radius:0.6rem;
                        border:2px solid {color};background-color:rgba(0,0,0,0.03);">
                <div style="font-size:0.85rem;color:{color};font-weight:700;">
                    QC DECISION
                </div>
                <h2 style="color:{color};margin:0.15rem 0 0.6rem 0;">{gate}</h2>
                <p style="margin:0.2rem 0;">
                    <strong>Predicted Defect:</strong>
                    <code>{result['predicted_class']}</code>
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

    images = [Image.open(BytesIO(f.getvalue())).convert("RGB") for f in uploaded_files]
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
        for file, res in zip(uploaded_files, results)
    ]
    df = pd.DataFrame(rows)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUTO-PASS", int((df["QC Decision"] == "AUTO-PASS").sum()))
    col2.metric("MANUAL REVIEW", int((df["QC Decision"] == "MANUAL REVIEW").sum()))
    col3.metric("REJECT", int((df["QC Decision"] == "REJECT").sum()))
    col4.metric("Avg Latency", f"{df['Latency (ms)'].mean():.1f} ms")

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

    st.markdown("**Supported Defect Classes (10)**")
    st.write(", ".join(f"`{name}`" for name in CLASS_NAMES))

    gradcam_path = PROJECT_ROOT / "colab_outputs" / "gradcam_samples.png"
    gallery_path = PROJECT_ROOT / "colab_outputs" / "failure_case_gallery.png"

    if gradcam_path.exists():
        st.markdown("**Grad-CAM Explainability Samples**")
        st.image(str(gradcam_path), use_container_width=True)
    if gallery_path.exists():
        st.markdown("**Test Set Failure Case Gallery**")
        st.image(str(gallery_path), use_container_width=True)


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
