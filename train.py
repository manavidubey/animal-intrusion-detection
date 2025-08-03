import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os
import base64
import time

# Load models
custom_model_path = r"C:\Users\manav\runs\detect\train31\weights\best.pt"
custom_model = YOLO(custom_model_path)
coco_model = YOLO("yolo12n.pt")

# Get class labels
custom_labels = list(custom_model.names.values())
coco_labels = list(coco_model.names.values())

# Dangerous animal names
dangerous_animal_names = ['lion', 'tiger', 'leopard', 'cheetah', 'panther', 'hyena', 'wolf', 'bear']

# Alarm sound
def play_alarm():
    with open("alarm.mp3", "rb") as f:
        data = f.read()
        b64 = base64.b64encode(data).decode()
        md = f"""
        <audio autoplay>
        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
        </audio>
        """
        st.markdown(md, unsafe_allow_html=True)

# UI setup
st.title("🦁 Wildlife Detection System")
st.write("Detect animals in uploaded media or real-time feed using YOLOv8.")

model_option = st.radio("Select model to use:", ("Use Case 1 - Dangerous Animal Entering", "Use Case 2 - Crop Protection"))
input_option = st.radio("Choose input type:", ("Upload Image/Video", "Use Webcam (Real-time)"))

model = custom_model if model_option == "Use Case 1 - Dangerous Animal Entering" else coco_model
class_labels = custom_labels if model == custom_model else coco_labels

alert_placeholder = st.empty()

def draw_boxes_without_conf(img, boxes, class_ids):
    for box, cls_id in zip(boxes, class_ids):
        if cls_id >= len(class_labels):
            continue
        x1, y1, x2, y2 = map(int, box[:4])
        label = class_labels[cls_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return img

def log_wrong_detection(img, predicted_label, model_used, correct_label=None):
    log_dir = "incorrect_predictions"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = int(time.time())
    img_filename = f"{log_dir}/{timestamp}_wrong.jpg"
    cv2.imwrite(img_filename, img)
    with open(f"{log_dir}/{timestamp}_meta.txt", "w") as f:
        f.write(f"Model used: {model_used}\n")
        f.write(f"Predicted label: {predicted_label}\n")
        f.write(f"Correct label: {correct_label if correct_label else 'Not provided'}\n")
        f.write("User marked this as incorrect.\n")
    st.info("📝 Logged for future model improvement.")

def process_webcam():
    stframe = st.empty()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("🚫 Unable to access webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=0.3, iou=0.5)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        annotated = draw_boxes_without_conf(frame.copy(), boxes, class_ids)
        detected_class_names = [class_labels[class_id] for class_id in class_ids if class_id < len(class_labels)]
        unique_classes = list(set(detected_class_names))

        if unique_classes:
            st.markdown("### 💾 Detected Animal Classes:")
            for cls in unique_classes:
                if cls.lower() in dangerous_animal_names:
                    st.markdown(f"<h3 style='color:red;'>🚨 {cls.upper()} (DANGEROUS)</h3>", unsafe_allow_html=True)
                    play_alarm()
                else:
                    st.markdown(f"<h3 style='color:green;'> {cls.upper()}</h3>", unsafe_allow_html=True)
        else:
            st.markdown("<h3 style='color:blue;'>No animals detected.</h3>", unsafe_allow_html=True)

        stframe.image(annotated, channels="BGR", use_column_width=True)
        time.sleep(0.1)

    cap.release()

if input_option == "Upload Image/Video":
    uploaded_file = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])

    if uploaded_file is not None:
        file_type = uploaded_file.type

        if file_type.startswith("image"):
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)
            results = model(image, conf=0.3, iou=0.3)
            boxes = results[0].boxes.xyxy.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            annotated_img = draw_boxes_without_conf(image.copy(), boxes, class_ids)
            detected_class_names = [class_labels[class_id] for class_id in class_ids if class_id < len(class_labels)]
            unique_classes = list(set(detected_class_names))

            if unique_classes:
                st.markdown("### 💾 Detected Animal Classes:")
                for cls in unique_classes:
                    if cls.lower() in dangerous_animal_names:
                        st.markdown(f"<h3 style='color:red;'>🚨 {cls.upper()} (DANGEROUS)</h3>", unsafe_allow_html=True)
                        play_alarm()
                    else:
                        st.markdown(f"<h3 style='color:green;'>✅ {cls.upper()}</h3>", unsafe_allow_html=True)
            else:
                st.markdown("<h3 style='color:blue;'>No animals detected.</h3>", unsafe_allow_html=True)

            st.image(image, caption="Uploaded Image", channels="BGR")
            st.image(annotated_img, caption="Detected Image", channels="BGR")
            with st.expander("🔍 Detection Debug Info"):
                st.write("Class IDs:", class_ids)
                st.write("Boxes:", boxes)
            correct_label = st.text_input("✏️ If any of the detections are wrong, enter the correct label:")
            if st.button("❌ Mark Detection as Incorrect"):
                for label in unique_classes:
                    log_wrong_detection(image, label, model_option, correct_label)

        elif file_type.startswith("video"):
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                results = model(frame, conf=0.3, iou=0.5)
                boxes = results[0].boxes.xyxy.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                annotated = draw_boxes_without_conf(frame.copy(), boxes, class_ids)
                detected_class_names = [class_labels[class_id] for class_id in class_ids if class_id < len(class_labels)]
                unique_classes = list(set(detected_class_names))

                if unique_classes:
                    st.markdown("### 💾 Detected Animal Classes:")
                    for cls in unique_classes:
                        if cls.lower() in dangerous_animal_names:
                            st.markdown(f"<h3 style='color:red;'>🚨 {cls.upper()} (DANGEROUS)</h3>", unsafe_allow_html=True)
                            play_alarm()
                        else:
                            st.markdown(f"<h3 style='color:green;'>✅ {cls.upper()}</h3>", unsafe_allow_html=True)
                else:
                    st.markdown("<h3 style='color:blue;'>No animals detected.</h3>", unsafe_allow_html=True)

                stframe.image(annotated, channels="BGR", use_column_width=True)
            cap.release()

elif input_option == "Use Webcam (Real-time)":
    if st.button("Start Webcam"):
        process_webcam()

# Triggering model retraining
def retrain_model():
    model = YOLO(r"C:\Users\manav\runs\detect\train31\weights\best.pt")
    model.train(data='incorrect_predictions.yaml', epochs=5, imgsz=640)
    st.success("Model retrained with new data.")

if st.button("Retrain Model"):
    retrain_model()
