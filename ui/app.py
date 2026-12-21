# Streamlit UI - calls FastAPI API over HTTP

import io
import json
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

# Page config
st.set_page_config(
    page_title="AI Industrial Inspection",
    page_icon="🏭",
    layout="wide",
)

# API URL (can be set via environment variable or secrets)
API_URL = st.secrets.get("API_URL", "http://localhost:8000")

# Sidebar - settings
st.sidebar.title("⚙️ Settings")
api_url = st.sidebar.text_input("API URL", value=API_URL)
confidence_threshold = st.sidebar.slider(
    "QC Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.70,
    step=0.05,
    help="Confidence above this = AUTO-PASS, below half = REJECT",
)

# Mode selection
mode = st.sidebar.radio("Inspection Mode", ["Single Image", "Batch Inspection"])

# Helper functions
def call_predict(image_file, threshold):
    """Send single image to /predict endpoint."""
    files = {"file": (image_file.name, image_file.getvalue(), image_file.type)}
    params = {"return_gradcam": "false"}
    response = requests.post(f"{api_url}/predict", files=files, params=params)
    if response.status_code == 200:
        return response.json()
    else:
        st.error(f"Prediction failed: {response.text}")
        return None


def call_predict_batch(files_list, threshold):
    """Send multiple images to /predict-batch endpoint."""
    files = [
        ("files", (f.name, f.getvalue(), f.type)) for f in files_list
    ]
    response = requests.post(f"{api_url}/predict-batch", files=files)
    if response.status_code == 200:
        return response.json()
    else:
        st.error(f"Batch prediction failed: {response.text}")
        return None


def call_health():
    """Check /health endpoint."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        return response.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def call_model_info():
    """Get /model-info endpoint."""
    try:
        response = requests.get(f"{api_url}/model-info", timeout=5)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


# Main title
st.title("🏭 AI Industrial Inspection")
st.markdown("Steel surface defect detection using EfficientNet-B0 + ONNX Runtime")

# Check API health
health = call_health()
if health.get("status") == "healthy":
    st.sidebar.success("✅ API Connected")
else:
    st.sidebar.error("❌ API Not Connected")
    st.sidebar.info("Start the API: `uvicorn api.main:app --host 0.0.0.0 --port 8000`")

# Model info
model_info = call_model_info()
if model_info and "num_classes" in model_info:
    st.sidebar.info(f"**Model:** {model_info.get('architecture', 'N/A')}")
    st.sidebar.info(f"**Classes:** {model_info.get('num_classes', 'N/A')}")

# ============ SINGLE IMAGE MODE ============
if mode == "Single Image":
    st.header("📸 Single Image Inspection")

    uploaded_file = st.file_uploader(
        "Upload steel surface image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload an image of a steel surface for defect classification",
    )

    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_column_width=True)

        # Run prediction
        with st.spinner("Analyzing image..."):
            result = call_predict(uploaded_file, confidence_threshold)

        if result:
            with col2:
                st.subheader("Prediction Result")

                # Prediction card
                pred_class = result["predicted_class"]
                confidence = result["confidence"]
                pass_fail = result["pass_fail"]
                latency = result["latency_ms"]

                # Color based on pass/fail
                if pass_fail == "AUTO-PASS":
                    color = "green"
                elif pass_fail == "MANUAL REVIEW":
                    color = "orange"
                else:
                    color = "red"

                st.markdown(f"""
                <div style="padding: 1rem; border-radius: 0.5rem; border: 2px solid {color};">
                    <h3 style="color: {color}; margin: 0;">{pass_fail}</h3>
                    <p><strong>Predicted Class:</strong> {pred_class}</p>
                    <p><strong>Confidence:</strong> {confidence:.2%}</p>
                    <p><strong>Latency:</strong> {latency} ms</p>
                </div>
                """, unsafe_allow_html=True)

                # Top-3 predictions
                st.subheader("Top 3 Predictions")
                for pred in result["top_3"]:
                    st.progress(pred["confidence"], text=f"{pred['class_name']}: {pred['confidence']:.2%}")

# ============ BATCH MODE ============
else:
    st.header("📦 Batch Inspection")

    uploaded_files = st.file_uploader(
        "Upload multiple steel surface images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        help="Upload multiple images for batch inspection",
    )

    if uploaded_files:
        st.info(f"Selected {len(uploaded_files)} images")

        if st.button("Run Batch Inspection"):
            with st.spinner(f"Processing {len(uploaded_files)} images..."):
                result = call_predict_batch(uploaded_files, confidence_threshold)

            if result:
                st.success(f"Processed {result['total_count']} images")

                # Results table
                rows = []
                for item in result["results"]:
                    rows.append({
                        "Filename": item["filename"],
                        "Predicted Class": item["predicted_class"],
                        "Confidence": f"{item['confidence']:.2%}",
                        "Pass/Fail": item["pass_fail"],
                    })

                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)

                # Download CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results CSV",
                    data=csv,
                    file_name="inspection_results.csv",
                    mime="text/csv",
                )

                # Summary stats
                col1, col2, col3 = st.columns(3)
                auto_pass = sum(1 for r in result["results"] if r["pass_fail"] == "AUTO-PASS")
                manual = sum(1 for r in result["results"] if r["pass_fail"] == "MANUAL REVIEW")
                reject = sum(1 for r in result["results"] if r["pass_fail"] == "REJECT")

                with col1:
                    st.metric("AUTO-PASS", auto_pass)
                with col2:
                    st.metric("MANUAL REVIEW", manual)
                with col3:
                    st.metric("REJECT", reject)

# ============ FOOTER ============
st.markdown("---")
st.markdown(
    "AI Industrial Inspection | EfficientNet-B0 + ONNX Runtime | "
    "Macro F1: 0.6277 | Test Accuracy: 0.7003"
)
