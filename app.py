import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

FOLDER = Path(__file__).parent  # model files sit next to app.py

st.set_page_config(page_title="PlantGuard", page_icon="🌿", layout="centered")

st.markdown("""
<style>
.header {background: linear-gradient(135deg, #14532d, #22c55e); color: white;
         padding: 28px; border-radius: 18px; text-align: center; margin-bottom: 24px;}
.header h1 {color: white; margin: 0; padding: 0;}
.header p {margin: 8px 0 0; opacity: .92;}
.card {padding: 18px 22px; border-radius: 14px; margin-bottom: 14px; color: #111;}
.healthy {background: #dcfce7; border: 2px solid #16a34a;}
.sick {background: #fee2e2; border: 2px solid #dc2626;}
.card h3 {margin: 0; padding: 0; color: #111;}
.card p {margin: 6px 0 0;}
</style>
<div class="header">
  <h1>🌿 PlantGuard</h1>
  <p>Upload a leaf photo to find out if the plant is healthy or diseased</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    model = tf.keras.models.load_model(FOLDER / "plantguard.keras", compile=False)
    class_names = json.loads((FOLDER / "class_names.json").read_text())
    return model, class_names


def split_name(label):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')"""
    plant, _, condition = label.partition("___")
    return (plant.replace("_", " ").strip(),
            condition.replace("_", " ").strip())


model, class_names = load_model()

with st.sidebar:
    st.header("Supported plants")
    for plant in sorted({split_name(c)[0] for c in class_names}):
        st.write("•", plant)

file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("For best results, use a clear photo of a single leaf.")
    st.stop()

image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")

# Resize only: pixel scaling is done inside the model
x = tf.image.resize(np.array(image, dtype="float32"), (224, 224))[None, ...]
with st.spinner("Analyzing..."):
    probs = model.predict(x, verbose=0)[0]

top3 = np.argsort(probs)[::-1][:3]
plant, condition = split_name(class_names[top3[0]])
confidence = float(probs[top3[0]])
healthy = condition.lower() == "healthy"

left, right = st.columns(2, gap="large")
with left:
    st.image(image, use_container_width=True)
with right:
    style = "healthy" if healthy else "sick"
    title = "✅ Healthy" if healthy else "⚠️ Diseased"
    detail = "No disease detected" if healthy else condition
    st.markdown(f"""<div class="card {style}">
    <h3>{title}</h3>
    <p><b>Plant:</b> {plant}</p>
    <p><b>Result:</b> {detail}</p>
    </div>""", unsafe_allow_html=True)
    st.metric("Confidence", f"{confidence:.1%}")
    if confidence < 0.6:
        st.warning("Low confidence. Try a clearer photo.")

st.subheader("Top 3 predictions")
for i in top3:
    p, c = split_name(class_names[i])
    st.progress(float(probs[i]), text=f"{p} - {c}: {probs[i]:.1%}")

st.caption("Educational project. Not a substitute for advice from an agricultural expert.")
