import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="AI Customs X-Ray Scanner",
    page_icon="🛃",
    layout="wide"
)

st.title("🛃 AI Customs Baggage & Cargo X-Ray Triage")
st.markdown("Automated detection of prohibited sharp & metallic items using **PyTorch + YOLOv8**.")

@st.cache_resource
def load_model():
    return YOLO("models/best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model at `models/best.pt`. Make sure you run `python src/train.py` first.\n\nError: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Scanner Settings")
conf_threshold = st.sidebar.slider(
    "Detection Confidence Threshold",
    min_value=0.15,
    max_value=0.90,
    value=0.40,
    step=0.05
)

uploaded_file = st.file_uploader(
    "Upload Baggage / Cargo X-Ray Scan (.jpg, .png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    results = model.predict(image, conf=conf_threshold)[0]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original X-Ray Scan")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("AI Threat Detection Overlay")
        annotated = results.plot()[:, :, ::-1]  # Convert BGR to RGB
        st.image(annotated, use_container_width=True)

    # Triage Decision Logic
    detections = []
    for box in results.boxes:
        cls_name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        detections.append({
            "Prohibited Item": cls_name.replace("_", " "),
            "Confidence": f"{conf:.1%}",
            "Risk Level": "HIGH"
        })

    st.divider()
    if detections:
        st.error(f"🚨 MANUAL INSPECTION REQUIRED — {len(detections)} restricted item(s) flagged.")
        st.dataframe(pd.DataFrame(detections), use_container_width=True)
    else:
        st.success("✅ CLEAR — No prohibited items detected above threshold.")
