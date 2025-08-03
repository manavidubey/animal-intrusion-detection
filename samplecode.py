import torch
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from utils.general import non_max_suppression, xywh2xyxy                                   # type: ignore
from utils.torch_utils import select_device                                               # type: ignore
from models.common import DetectMultiBackend                                               # type: ignore
import os

def load_model(weights_path='yolov5s.pt'):
    device = select_device('')
    model = DetectMultiBackend(weights_path, device=device)
    return model, device

def train_model(model, data_yaml, epochs=10, batch_size=16, img_size=416, weights_path='yolov5s.pt'):
    command = f"python train.py --img {img_size} --batch {batch_size} --epochs {epochs} --data {data_yaml} --weights {weights_path} --cache"
    os.system(command)

def evaluate_model(model, image_path, conf_threshold=0.4):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = model(img_rgb)

    pred = results.pred[0]
    pred = non_max_suppression(pred, conf_threshold)

    plt.imshow(img_rgb)
    ax = plt.gca()

    for det in pred[0]:
        if det is not None:
            xywh = det[:4]
            conf = det[4]
            cls = int(det[5])
            label = f"{model.names[cls]} {conf:.2f}"

            xyxy = xywh2xyxy(xywh)
            ax.add_patch(plt.Rectangle((xyxy[0], xyxy[1]), xyxy[2] - xyxy[0], xyxy[3] - xyxy[1], fill=False, color='red', linewidth=3))
            ax.text(xyxy[0], xyxy[1], label, color='red', fontsize=8, verticalalignment='top')

    plt.show()

def load_and_infer(image_path, model_path='runs/train/exp/weights/best.pt'):
    model, device = load_model(model_path)
    evaluate_model(model, image_path)

data_yaml = 'custom_data.yaml'
epochs = 10
batch_size = 16
img_size = 416

train_model(model=None, data_yaml=data_yaml, epochs=epochs, batch_size=batch_size, img_size=img_size)

model, device = load_model('runs/train/exp/weights/best.pt')

load_and_infer('test_image.jpg', model_path='runs/train/exp/weights/best.pt')
