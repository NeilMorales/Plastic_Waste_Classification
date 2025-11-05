"""
Streamlit web application for plastic waste classification (PyTorch + GradCAM compatible)
"""

import json
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import torch
import matplotlib.pyplot as plt
import os
import sys

# Add backend project src directory to PATH
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(ROOT, "src")
sys.path.append(SRC_PATH)

from utils import load_config
from preprocessing import preprocess_image_array, denormalize_image
from evaluate import make_gradcam_heatmap, visualize_gradcam, get_last_conv_layer_name


# -------------------------------------------------------------------------------------
# STREAMLIT CONFIGURATION
# -------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Plastic Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #2E7D32; text-align: center; margin-bottom: 2rem; }
    .sub-header { font-size: 1.5rem; color: #388E3C; margin-top: 1rem; }
    .prediction-box { padding: 1rem; border-radius: 0.5rem; background-color: #E8F5E9; border: 2px solid #4CAF50; }
    .info-box { padding: 1rem; border-radius: 0.5rem; background-color: #E3F2FD; border: 2px solid #2196F3; }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------------------------
# LOAD MODEL WITH CACHING
# -------------------------------------------------------------------------------------
@st.cache_resource
def load_model_cached(model_path):
    """Load trained PyTorch model"""
    try:
        model = torch.load(model_path, map_location=torch.device("cpu"))
        model.eval()
        return model
    except Exception as e:
        st.error(f"🔥 Error loading model: {str(e)}")
        return None


@st.cache_data
def load_config_cached(config_path):
    """Load YAML config"""
    return load_config(config_path)


# -------------------------------------------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------------------------------------------
def predict_image(model, image, config):
    """Process + Predict image"""
    img = preprocess_image_array(
        image,
        target_size=(config['preprocessing']['img_height'], config['preprocessing']['img_width']),
        normalization=config['preprocessing']['normalization']
    )

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output[0], dim=0).numpy()

    return probs, img


# -------------------------------------------------------------------------------------
# PLASTIC TYPE INFORMATION
# -------------------------------------------------------------------------------------
def get_plastic_info(class_name):
    info = {
        "PET": ("Polyethylene Terephthalate", "1", "Yes", "Water bottles, beverage bottles", "Remove caps and labels"),
        "HDPE": ("High-Density Polyethylene", "2", "Yes", "Detergent bottles, milk containers", "Recycle with cap ON"),
        "PVC": ("Polyvinyl Chloride", "3", "Rarely", "Pipes, plastic films", "Check local guidelines"),
        "LDPE": ("Low-Density Polyethylene", "4", "Sometimes", "Plastic bags, wraps", "Return to store bins"),
        "PP": ("Polypropylene", "5", "Yes", "Food containers, bottle caps", "Wash and dry"),
        "PS": ("Polystyrene", "6", "Rarely", "Foam cups, packaging", "Avoid when possible"),
        "Other": ("Mixed plastics", "7", "Varies", "Polycarbonate, bioplastics", "Check recycling rules"),
        "Non-plastic": ("Non-plastic object", "-", "-", "Metal, paper, etc.", "Identify disposal type")
    }

    full_name, code, recyclable, usage, tip = info.get(class_name, ("N/A", "-", "-", "-", ""))
    return {
        "full_name": full_name,
        "code": code,
        "recyclable": recyclable,
        "common_uses": usage,
        "recycling_tip": tip
    }


# -------------------------------------------------------------------------------------
# MAIN STREAMLIT UI
# -------------------------------------------------------------------------------------
def main():
    st.markdown('<h1 class="main-header">♻️ Plastic Waste Classification System</h1>', unsafe_allow_html=True)

    config = load_config_cached("config/config.yaml")

    # Load class names
    labels_file = config["paths"]["labels_file"]

    if os.path.exists(labels_file):
        with open(labels_file, "r") as f:
            labels_json = json.load(f)
        class_names = list(labels_json.values())
    else:
        st.error("labels.json not found. Run export_model.py first.")
        return

    with st.sidebar:
        st.markdown("### 🔧 Settings")

        model_path = st.text_input("Model Path", value=config["paths"]["best_model"])
        enable_gradcam = st.checkbox("Enable Grad-CAM", True)
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

        st.markdown("### 📊 Classes:")
        for idx, cls in enumerate(class_names):
            st.text(f"{idx+1}. {cls}")

    # Load model
    model = load_model_cached(model_path)
    if not model:
        return

    st.success("✔ Model Loaded Successfully")

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<h3 class="sub-header">📷 Input Image</h3>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        probs, processed_img = predict_image(model, img_array, config)

        idx = np.argmax(probs)
        top_class = class_names[idx]
        confidence = probs[idx]

        with col2:
            st.markdown('<h3 class="sub-header">🎯 Prediction</h3>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="prediction-box">
                    <h2>{top_class}</h2>
                    <p><strong>{confidence*100:.2f}% Confidence</strong></p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Grad-CAM section
        if enable_gradcam:
            st.markdown('<h3 class="sub-header">🔥 Grad-CAM Visualization</h3>', unsafe_allow_html=True)
            try:
                heatmap = make_gradcam_heatmap(processed_img, model, get_last_conv_layer_name(model), idx)
                overlay = visualize_gradcam(denormalize_image(processed_img), heatmap)

                st.image(overlay, caption="Model Focus Area (Grad-CAM)", use_container_width=True)

            except Exception as e:
                st.error(f"Grad-CAM error: {e}")

        # Plastic info box
        info = get_plastic_info(top_class)
        st.markdown(f"""
        <div class="info-box">
            <h4>🏷️ {info['full_name']}</h4>
            <p><strong>Code:</strong> {info['code']}</p>
            <p><strong>Recyclable:</strong> {info['recyclable']}</p>
            <p><strong>Uses:</strong> {info['common_uses']}</p>
            <p><strong>Tip:</strong> {info['recycling_tip']}</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
