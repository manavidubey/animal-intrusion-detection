import os
import numpy as np
import cv2
import random
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Set the path to your image directory
image_dir = r"C:\Users\manav\Desktop\animal_intrusion_detector\Wild-6\valid\images"

# 1. Load image
def load_image(path):
    image = Image.open(path).convert('RGB')  # Ensure RGB format
    return np.array(image)

# 2. Save image
def save_image(image, path):
    img = Image.fromarray(image.astype(np.uint8))
    img.save(path)

# 3. Basic augmentation: flip, rotate, zoom
def basic_augmentation(image):
    rows, cols = image.shape[:2]

    # Random flip
    if random.random() > 0.5:
        image = cv2.flip(image, 1)

    # Random rotation
    angle = random.uniform(-40, 40)
    M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
    image = cv2.warpAffine(image, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)

    # Random zoom
    zoom_factor = random.uniform(0.8, 1.2)
    resized = cv2.resize(image, None, fx=zoom_factor, fy=zoom_factor, interpolation=cv2.INTER_LINEAR)
    # Crop or pad to original size
    if zoom_factor < 1.0:
        pad_h = (rows - resized.shape[0]) // 2
        pad_w = (cols - resized.shape[1]) // 2
        image = cv2.copyMakeBorder(resized, pad_h, rows - resized.shape[0] - pad_h,
                                   pad_w, cols - resized.shape[1] - pad_w, cv2.BORDER_REFLECT)
    else:
        start_h = (resized.shape[0] - rows) // 2
        start_w = (resized.shape[1] - cols) // 2
        image = resized[start_h:start_h+rows, start_w:start_w+cols]

    return image

# Custom augmentations
def add_gaussian_noise(image):
    row, col, ch = image.shape
    gauss = np.random.normal(0, 25, (row, col, ch))
    return np.clip(image + gauss, 0, 255).astype(np.uint8)

def apply_motion_blur(image):
    size = random.choice([3, 5, 7])
    kernel = np.zeros((size, size))
    kernel[int((size - 1) / 2), :] = np.ones(size)
    kernel /= size
    return cv2.filter2D(image, -1, kernel)

def apply_fog_effect(image):
    grey = np.ones_like(image) * 128
    foggy = cv2.addWeighted(image, 0.6, grey, 0.4, 0)
    return cv2.GaussianBlur(foggy, (5, 5), 0)

def apply_warmth_effect(image):
    warm_filter = np.array([1.2, 1.0, 0.8])
    return np.clip(image * warm_filter, 0, 255).astype(np.uint8)

def add_random_shadow(image):
    h, w, _ = image.shape
    shadow_intensity = random.uniform(0.2, 0.7)
    shadow_width = random.randint(50, 150)
    shadow_offset = random.randint(0, w - shadow_width)
    shadow = np.zeros_like(image)
    shadow[:, shadow_offset:shadow_offset + shadow_width] = shadow_intensity * 255
    return cv2.addWeighted(image, 1, shadow, 0.3, 0)

def apply_heatmap(image):
    return cv2.applyColorMap(image, cv2.COLORMAP_JET)

def apply_low_light(image):
    return np.clip(image * 0.4, 0, 255).astype(np.uint8)

# Get all image paths in subdirectories
image_files = []
for root, dirs, files in os.walk(image_dir):
    for file in files:
        if file.endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(os.path.join(root, file))

# Augment each image
for image_file in image_files:
    original = load_image(image_file)

    for i in range(5):  # Number of augmented images per file
        augmented = basic_augmentation(original.copy())

        effect = random.choice(['noise', 'motion_blur', 'fog', 'warmth', 'shadow', 'heatmap', 'low_light'])

        if effect == 'noise':
            augmented = add_gaussian_noise(augmented)
        elif effect == 'motion_blur':
            augmented = apply_motion_blur(augmented)
        elif effect == 'fog':
            augmented = apply_fog_effect(augmented)
        elif effect == 'warmth':
            augmented = apply_warmth_effect(augmented)
        elif effect == 'shadow':
            augmented = add_random_shadow(augmented)
        elif effect == 'heatmap':
            augmented = apply_heatmap(augmented)
        elif effect == 'low_light':
            augmented = apply_low_light(augmented)

        # Save the result
        base_name = os.path.basename(image_file)
        save_path = os.path.join(os.path.dirname(image_file), f"aug_{i}_{base_name}")
        save_image(augmented, save_path)
