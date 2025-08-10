# app.py

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import cv2

# Load model
model = load_model('./model/face_mask_detector.keras')

st.title("😷 Face Mask Detection App")
st.write("Upload an image and see if the person is wearing a face mask or not.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess
    img_resized = image.resize((100, 100))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict
    prediction = model.predict(img_array)
    class_names = ["No Mask", "Mask"]
    predicted_label = class_names[np.argmax(prediction)]

    # Output
    st.markdown(f"### ✅ Prediction: **{predicted_label}**")
