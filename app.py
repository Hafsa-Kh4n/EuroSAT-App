import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model("EuroSAT_CNN_Model.h5")

# Class labels (EuroSAT has 10 classes)
class_names = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

# App UI
st.title("🌍 EuroSAT Land Cover Classification")
st.write("Upload a satellite image and let the model predict the land type!")

uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img_resized = img.resize((64, 64))
    img_array = np.expand_dims(np.array(img_resized) / 255.0, axis=0)

    # Predict
    preds = model.predict(img_array)
    pred_class = class_names[np.argmax(preds)]
    confidence = np.max(preds) * 100

    st.success(f"🧭 Predicted Class: **{pred_class}**")
    st.progress(int(confidence))
    st.info(f"Model Confidence: {confidence:.2f}%")
