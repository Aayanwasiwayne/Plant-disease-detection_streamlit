import os
import json
from PIL import Image
import numpy as np
import tensorflow as tf
import streamlit as st
from streamlit_option_menu import option_menu

# Page Configuration
st.set_page_config(
    page_title="PlantGuard - AI Disease Detector",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Pro Look
st.markdown("""
    <style>
    .main {background-color: #0f172a;}
    .stApp {background-color: #0f172a; color: white;}
    h1, h2, h3 {color: #22c55e; font-family: 'Segoe UI', sans-serif;}
    .stButton>button {
        background-color: #22c55e;
        color: black;
        font-weight: bold;
        border-radius: 12px;
        height: 3em;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #16a34a;
        color: white;
    }
    .uploaded-image {
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(34, 197, 94, 0.3);
    }
    .result-box {
        background-color: #1e2937;
        padding: 20px;
        border-radius: 15px;
        border: 2px solid #22c55e;
    }
    </style>
""", unsafe_allow_html=True)

# Load Model & Class Indices
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "trained_model", "plant_disease_prediction_model.h5")
    return tf.keras.models.load_model(model_path)

@st.cache_data
def load_class_indices():
    with open(os.path.join(os.path.dirname(__file__), "class_indices.json")) as f:
        return json.load(f)

model = load_model()
class_indices = load_class_indices()

# Sidebar Navigation
with st.sidebar:
    selected = option_menu(
        menu_title="PlantGuard",
        options=["Home", "Disease Detector", "About", "How it Works"],
        icons=["house", "camera", "info-circle", "book"],
        menu_icon="leaf",
        default_index=1,
        styles={
            "container": {"padding": "5px", "background-color": "#1e2937"},
            "icon": {"color": "#22c55e", "font-size": "20px"},
            "nav-link": {"font-size": "16px", "text-align": "left", "margin": "5px"},
            "nav-link-selected": {"background-color": "#22c55e", "color": "black"},
        }
    )

# ==================== MAIN APP ====================

if selected == "Home":
    st.title("🌿 Welcome to **PlantGuard**")
    st.markdown("### AI-Powered Plant Disease Detection System")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.image("https://source.unsplash.com/800x400/?plants,agriculture", use_column_width=True)
        st.markdown("""
        **PlantGuard** uses deep learning to instantly detect diseases in plant leaves with high accuracy.
        Upload a clear photo of any leaf and get instant diagnosis.
        """)
    with col2:
        st.metric("Supported Plants", "38 Classes")
        st.metric("Accuracy", "92%+")
        st.metric("Response Time", "< 2 seconds")

elif selected == "Disease Detector":
    st.title("🌱 Disease Detector")
    st.markdown("Upload a clear image of a plant leaf to detect diseases")

    uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image.resize((300, 300)), caption="Uploaded Image", use_column_width=True)
        
        with col2:
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("Analyzing with AI model..."):
                    # Preprocess
                    img_array = np.array(image.resize((224, 224)))
                    img_array = np.expand_dims(img_array, axis=0) / 255.0
                    
                    # Predict
                    predictions = model.predict(img_array)
                    predicted_index = np.argmax(predictions[0])
                    confidence = predictions[0][predicted_index] * 100
                    
                    predicted_class = class_indices[str(predicted_index)]
                    disease_name = predicted_class.replace("___", " - ")
                    
                    # Display Result
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.success(f"**Diagnosis:** {disease_name}")
                    st.info(f"**Confidence:** {confidence:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Confidence Bar
                    st.progress(confidence / 100)
                    
                    # Health Status
                    if confidence > 85:
                        st.balloons()

elif selected == "About":
    st.title("About PlantGuard")
    st.write("""
    PlantGuard is a state-of-the-art deep learning application designed to help farmers, 
    gardeners, and agricultural professionals quickly identify plant diseases from leaf images.
    
    Built with:
    - **TensorFlow** + **Keras** for deep learning
    - **Streamlit** for beautiful web interface
    - Trained on the famous PlantVillage dataset (38 classes)
    """)

elif selected == "How it Works":
    st.title("How It Works")
    st.markdown("""
    1. **Upload** a clear photo of the affected plant leaf
    2. **Our AI Model** analyzes the image using Convolutional Neural Networks
    3. **Get Instant Results** with disease name and confidence score
    
    **Tips for Best Results:**
    - Use good lighting
    - Take close-up photos of the leaf
    - Make sure the leaf is in focus
    - Avoid blurry or dark images
    """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #64748b;'>Made with ❤️ for better agriculture | PlantGuard © 2026</p>",
    unsafe_allow_html=True
)