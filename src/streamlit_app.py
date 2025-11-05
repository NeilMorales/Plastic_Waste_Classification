"""
Streamlit web application for plastic waste classification
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Import your modules
from model_builder import build_model
from utils import load_config
from preprocessing import preprocess_image_pil, denormalize_tensor

# Page config
st.set_page_config(
    page_title="Plastic Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visibility
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Header */
    .main-header { 
        font-size: 3rem; 
        font-weight: 700;
        color: #1e293b; 
        text-align: center; 
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Prediction Box - High Contrast */
    .prediction-box { 
        padding: 2rem; 
        border-radius: 15px; 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.3);
        border: none;
        margin: 1rem 0;
    }
    
    .prediction-box h2 {
        color: white !important;
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.2);
    }
    
    .prediction-box h3 {
        color: #e2e8f0 !important;
        font-size: 1.3rem;
        font-weight: 500;
        margin: 0;
    }
    
    /* Info Box - Better Contrast */
    .info-box { 
        padding: 1.5rem; 
        border-radius: 12px; 
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        border: 2px solid #cbd5e1;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .info-box h4 {
        color: #1e293b !important;
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .info-box p {
        color: #475569 !important;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 0.8rem;
    }
    
    .info-box strong {
        color: #1e293b !important;
        font-weight: 600;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        border: 2px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        text-align: center;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    
    /* Success/Warning/Error Messages */
    .stSuccess {
        background-color: #dcfce7 !important;
        color: #166534 !important;
        border: 2px solid #22c55e !important;
    }
    
    .stWarning {
        background-color: #fef3c7 !important;
        color: #92400e !important;
        border: 2px solid #f59e0b !important;
    }
    
    .stError {
        background-color: #fee2e2 !important;
        color: #dc2626 !important;
        border: 2px solid #ef4444 !important;
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background-color: #f8fafc;
    }
    
    /* File Uploader */
    .stFileUploader > div {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 2rem;
    }
    
    .stFileUploader > div:hover {
        border-color: #667eea;
        background-color: #f1f5f9;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(102, 126, 234, 0.4);
    }
    
    /* High Confidence Badge */
    .high-confidence {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.5rem 0;
    }
    
    /* Low Confidence Badge */
    .low-confidence {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.5rem 0;
    }
    
    /* Section Headers */
    .section-header {
        color: #f1f5f9; /* Light gray/White */
        font-size: 1.6rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #475569; /* Soft gray underline */
        text-shadow: 1px 1px 3px rgba(0,0,0,0.5);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_config():
    """Load model and config with caching"""
    config = load_config("config/config.yaml")
    model = build_model(config)
    model.load_state_dict(torch.load(config["paths"]["best_model"], map_location='cpu'))
    model.eval()
    
    # Load class names
    labels_file = config["paths"]["labels_file"]
    if os.path.exists(labels_file):
        with open(labels_file, 'r') as f:
            class_names = json.load(f)
    else:
        class_names = config["dataset"]["classes"]
    
    return model, config, class_names

def get_plastic_info(class_name):
    """Get information about plastic types"""
    info_map = {
        "1_polyethylene_PET": {
            "name": "PET (Polyethylene Terephthalate)",
            "code": "1",
            "recyclable": "✅ Highly Recyclable",
            "uses": "Water bottles, food containers, clothing fibers",
            "tip": "Remove caps and labels before recycling"
        },
        "2_high_density_polyethylene_PE-HD": {
            "name": "HDPE (High-Density Polyethylene)",
            "code": "2", 
            "recyclable": "✅ Highly Recyclable",
            "uses": "Milk jugs, detergent bottles, pipes",
            "tip": "Can recycle with caps ON"
        },
        "3_polyvinylchloride_PVC": {
            "name": "PVC (Polyvinyl Chloride)",
            "code": "3",
            "recyclable": "⚠️ Rarely Recycled",
            "uses": "Pipes, vinyl siding, medical tubing",
            "tip": "Check local recycling guidelines"
        },
        "4_low_density_polyethylene_PE-LD": {
            "name": "LDPE (Low-Density Polyethylene)",
            "code": "4",
            "recyclable": "🔄 Sometimes Recycled",
            "uses": "Plastic bags, food wraps, squeeze bottles",
            "tip": "Return bags to store collection bins"
        },
        "5_polypropylene_PP": {
            "name": "PP (Polypropylene)",
            "code": "5",
            "recyclable": "✅ Recyclable",
            "uses": "Yogurt containers, bottle caps, straws",
            "tip": "Clean containers before recycling"
        },
        "6_polystyrene_PS": {
            "name": "PS (Polystyrene)",
            "code": "6",
            "recyclable": "❌ Rarely Recycled",
            "uses": "Foam cups, takeout containers, packing peanuts",
            "tip": "Avoid single-use when possible"
        },
        "7_other_resins": {
            "name": "Other Plastics",
            "code": "7",
            "recyclable": "❓ Varies by Type",
            "uses": "Mixed plastics, polycarbonate, bioplastics",
            "tip": "Check specific recycling rules"
        },
        "8_no_plastic": {
            "name": "Non-Plastic Material",
            "code": "-",
            "recyclable": "➡️ Different Stream",
            "uses": "Metal, paper, glass, organic materials",
            "tip": "Sort into appropriate recycling category"
        }
    }
    
    return info_map.get(class_name, {
        "name": "Unknown",
        "code": "?",
        "recyclable": "Unknown",
        "uses": "Unknown",
        "tip": "Consult local recycling guidelines"
    })

def predict_image(model, image, class_names):
    """Make prediction on uploaded image"""
    # Preprocess image
    input_tensor = preprocess_image_pil(image)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs[0], dim=0).numpy()
    
    return probabilities

def create_probability_chart(probabilities, class_names):
    """Create a horizontal bar chart of probabilities with better visibility"""
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('white')
    
    # Sort by probability
    sorted_indices = np.argsort(probabilities)[::-1]
    sorted_probs = probabilities[sorted_indices]
    sorted_names = [class_names[i] for i in sorted_indices]
    
    # Create color gradient - better visibility
    colors = []
    for prob in sorted_probs:
        if prob > 0.7:
            colors.append('#10b981')  # Green for high confidence
        elif prob > 0.3:
            colors.append('#f59e0b')  # Orange for medium confidence
        else:
            colors.append('#ef4444')  # Red for low confidence
    
    # Create horizontal bar chart
    bars = ax.barh(range(len(sorted_names)), sorted_probs, color=colors, alpha=0.8, height=0.6)
    
    # Customize chart for better readability
    ax.set_yticks(range(len(sorted_names)))
    clean_names = [name.replace('_', ' ').replace('-', ' ').title() for name in sorted_names]
    ax.set_yticklabels(clean_names, fontsize=11, fontweight='500')
    ax.set_xlabel('Confidence Score', fontsize=12, fontweight='600')
    ax.set_title('Prediction Confidence by Plastic Type', fontsize=14, fontweight='700', pad=20)
    ax.set_xlim(0, 1)
    
    # Style the chart
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cbd5e1')
    ax.spines['bottom'].set_color('#cbd5e1')
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax.set_facecolor('#f8fafc')
    
    # Add percentage labels with better contrast
    for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
        label_x = max(prob + 0.02, 0.05)  # Ensure label is visible
        text_color = 'white' if prob > 0.15 else 'black'
        if prob > 0.15:
            ax.text(prob/2, i, f'{prob:.1%}', va='center', ha='center', 
                   fontweight='bold', color='white', fontsize=10)
        else:
            ax.text(label_x, i, f'{prob:.1%}', va='center', ha='left', 
                   fontweight='bold', color='black', fontsize=10)
    
    plt.tight_layout()
    return fig

def main():
    st.markdown('<h1 class="main-header">♻️ Plastic Waste Classification System</h1>', unsafe_allow_html=True)
    
    # Load model and config
    try:
        model, config, class_names = load_model_and_config()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🔧 Model Information")
        st.info(f"**Architecture:** {config['model']['architecture']}")
        st.info(f"**Classes:** {len(class_names)}")
        st.info(f"**Image Size:** {config['preprocessing']['img_height']}x{config['preprocessing']['img_width']}")
        
        st.markdown("### 📊 Plastic Types")
        for i, cls in enumerate(class_names, 1):
            clean_name = cls.replace('_', ' ').title()
            st.text(f"{i}. {clean_name}")
        
        st.markdown("### ℹ️ How to Use")
        st.markdown("""
        1. Upload an image of plastic waste
        2. View the AI prediction
        3. Check recycling information
        4. See confidence scores for all types
        """)
    
    # Main content
    st.markdown("### 📸 Upload Your Image")
    uploaded_file = st.file_uploader(
        "Choose an image file", 
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a clear image of plastic waste for classification"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 🖼️ Your Image")
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            st.markdown("#### 🎯 AI Prediction")
            
            # Make prediction
            with st.spinner("Analyzing image..."):
                probabilities = predict_image(model, image, class_names)
            
            # Get top prediction
            top_idx = np.argmax(probabilities)
            top_class = class_names[top_idx]
            confidence = probabilities[top_idx]
            
            # Display main prediction with better visibility
            clean_class_name = top_class.replace('_', ' ').replace('-', ' ').title()
            st.markdown(f"""
            <div class="prediction-box">
                <h2>🎯 {clean_class_name}</h2>
                <h3>📊 {confidence:.1%} Confidence</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence badges with better visibility
            if confidence < 0.5:
                st.markdown("""
                <div class="low-confidence">
                    ⚠️ Very Low Confidence - Try a clearer image
                </div>
                """, unsafe_allow_html=True)
            elif confidence < 0.7:
                st.markdown("""
                <div class="low-confidence">
                    ⚠️ Low Confidence - Consider retaking the photo
                </div>
                """, unsafe_allow_html=True)
            elif confidence > 0.9:
                st.markdown("""
                <div class="high-confidence">
                    ✅ High Confidence Prediction!
                </div>
                """, unsafe_allow_html=True)
        
        # Detailed results section
        st.markdown("---")
        
        col3, col4 = st.columns([1, 1])
        
        with col3:
            st.markdown('<div class="section-header">📊 All Predictions</div>', unsafe_allow_html=True)
            
            # Create probability chart
            fig = create_probability_chart(probabilities, class_names)
            st.pyplot(fig)
        
        with col4:
            st.markdown('<div class="section-header">♻️ Recycling Information</div>', unsafe_allow_html=True)
            
            # Get plastic info
            info = get_plastic_info(top_class)
            
            st.markdown(f"""
            <div class="info-box">
                <h4>🏷️ {info['name']}</h4>
                <p><strong>Recycling Code:</strong> <span style="background: #667eea; color: white; padding: 2px 8px; border-radius: 4px; font-weight: bold;">{info['code']}</span></p>
                <p><strong>Recyclability:</strong> {info['recyclable']}</p>
                <p><strong>Common Uses:</strong> {info['uses']}</p>
                <p><strong>💡 Recycling Tip:</strong> {info['tip']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Detailed probability table
        st.markdown('<div class="section-header">📈 Detailed Confidence Scores</div>', unsafe_allow_html=True)
        
        prob_data = []
        for i, (cls, prob) in enumerate(zip(class_names, probabilities)):
            prob_data.append({
                "Rank": i + 1,
                "Plastic Type": cls.replace('_', ' ').title(),
                "Confidence": f"{prob:.1%}",
                "Raw Score": f"{prob:.4f}"
            })
        
        # Sort by probability
        prob_data.sort(key=lambda x: float(x["Raw Score"]), reverse=True)
        for i, item in enumerate(prob_data):
            item["Rank"] = i + 1
        
        st.dataframe(prob_data, use_container_width=True, hide_index=True)
    
    else:
        st.info("👆 Please upload an image to get started!")
        
        # Show example
        st.markdown("#### 🖼️ Example Images")
        st.markdown("Try uploading images of:")
        
        example_cols = st.columns(4)
        examples = [
            ("🍶", "Water bottles (PET)"),
            ("🥛", "Milk jugs (HDPE)"), 
            ("🥤", "Takeout containers (PS)"),
            ("🛍️", "Shopping bags (LDPE)")
        ]
        
        for col, (emoji, desc) in zip(example_cols, examples):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 2rem; text-align: center;">{emoji}</div>
                    <div style="text-align: center; font-size: 0.9rem;">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()