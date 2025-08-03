import streamlit as st
import cv2
import numpy as np
from roboflow import Roboflow
from PIL import Image
import tempfile
import os

rf = Roboflow(api_key="sP40V5NgENYlpiyhP7Em")  
project = rf.workspace("animal-ihvth").project("wild-cpbq1")
version = project.version(6)  
model = version.model  

if model is None:
    st.error("Error: Model could not be loaded. Please check the project and version.")
else:
    st.title("Animal Detection with YOLOv8")
    st.write("Upload an image or video to detect animals using a custom YOLOv8 model.")

    option = st.radio("Select input type:", ("Image", "Video"))

    if option == "Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)

            st.image(image, caption="Uploaded Image", channels="BGR")

            predictions = model.predict(image, confidence=40, overlap=30).json()

            for prediction in predictions["predictions"]:
                x_min, y_min, x_max, y_max = prediction["x"], prediction["y"], prediction["x2"], prediction["y2"]
                label = prediction["class"]
                confidence = prediction["confidence"]

                # Draw bounding box on the image
                cv2.rectangle(image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)
                cv2.putText(image, f"{label} {confidence:.2f}", (int(x_min), int(y_min) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # Show annotated image
            st.image(image, caption="Detected Image", channels="BGR")

            # Download option
            annotated_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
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

                predictions = model.predict(frame, confidence=40, overlap=30).json()

                for prediction in predictions["predictions"]:
                    x_min, y_min, x_max, y_max = prediction["x"], prediction["y"], prediction["x2"], prediction["y2"]
                    label = prediction["class"]
                    confidence = prediction["confidence"]

                    cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)
                    cv2.putText(frame, f"{label} {confidence:.2f}", (int(x_min), int(y_min) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                out.write(frame)
                stframe.image(frame, channels="BGR", use_column_width=True)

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
