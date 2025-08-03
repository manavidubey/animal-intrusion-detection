import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# Load YOLOv8 model
model = YOLO("yolo11n.pt")

st.title("YOLOv8 Object Detection")
st.write("Upload an image or video to detect animals using a custom YOLOv8 model.")

# Tabs for Image and Video
option = st.radio("Select input type:", ("Image", "Video"))

# ---- IMAGE SECTION ----
if option == "Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Read and decode image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        # Display original image
        st.image(image, caption="Uploaded Image", channels="BGR")

        # Object Detection
        results = model(image)
        annotated_img = results[0].plot()

        # Show result
        st.image(annotated_img, caption="Detected Image", channels="BGR")

        # Download option
        annotated_pil = Image.fromarray(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            annotated_pil.save(tmp_file.name)
            with open(tmp_file.name, "rb") as file:
                st.download_button("Download annotated image", file, "annotated.jpg", "image/jpeg")

# ---- VIDEO SECTION ----
elif option == "Video":
    uploaded_video = st.file_uploader("Upload a video...", type=["mp4", "avi", "mov"])

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        # Load the video
        cap = cv2.VideoCapture(tfile.name)

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Temp file to save output video
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

        stframe = st.empty()
        st.info("Processing video... Please wait.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLO detection
            results = model(frame)
            annotated_frame = results[0].plot()

            out.write(annotated_frame)

            # Display preview
            stframe.image(annotated_frame, channels="BGR", use_column_width=True)

        cap.release()
        out.release()
        st.success("Video processing complete!")

        with open(out_path, "rb") as video_file:
            st.download_button(
                label="Download annotated video",
                data=video_file,
                file_name="annotated_video.mp4",
                mime="video/mp4"
            )
