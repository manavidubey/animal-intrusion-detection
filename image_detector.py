import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

model = YOLO(r"C:\Users\manav\runs\detect\train31\weights\best.pt")

st.title("YOLOv8 Object Detection")
st.write("Upload an image to detect objects using a custom YOLOv8 model.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, caption="Uploaded Image", channels="BGR")

    results = model(image)
    annotated_img = results[0].plot()

    st.image(annotated_img, caption="Detected Image", channels="BGR")

    annotated_pil = Image.fromarray(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        annotated_pil.save(tmp_file.name)
        with open(tmp_file.name, "rb") as file:
            btn = st.download_button(
                label="Download annotated image",
                data=file,
                file_name="annotated.jpg",
                mime="image/jpeg"
            )
