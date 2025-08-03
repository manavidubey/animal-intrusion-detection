import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance

# Load image
image_path =  r"C:\Users\manav\Desktop\animal_intrusion_detector\Wild-6\valid\images\1 (108).jpg"
image = cv2.imread(image_path)

# Check if the image was loaded successfully
if image is None:
    print(f"Error: Could not load image from path: {image_path}")
    exit()  # Exit if the image can't be loaded
else:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 1. Fog effect simulation
def add_fog(image, fog_factor=0.5):
    fog = np.full_like(image, 255, dtype=np.uint8)  # Ensure the correct data type
    foggy = cv2.addWeighted(image, 1 - fog_factor, fog, fog_factor, 0)
    return foggy

# 2. Brightness, contrast, warmth adjustment
def adjust_brightness_contrast_warmth(image, brightness=1.2, contrast=1.2, warmth=1.1):
    img = Image.fromarray(image)
    enhancer_b = ImageEnhance.Brightness(img).enhance(brightness)
    enhancer_c = ImageEnhance.Contrast(enhancer_b).enhance(contrast)
    img_np = np.array(enhancer_c)
    img_np = img_np.astype(np.float32)
    img_np[..., 0] *= warmth  # warm effect by increasing red channel
    img_np = np.clip(img_np, 0, 255)
    return img_np.astype(np.uint8)

# 3. Shadow injection
def add_shadow(image):
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (w//4, h//4), (3*w//4, 3*h//4), 100, -1)
    shadow = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    return cv2.subtract(image, shadow)

# 4. Color jitter
def color_jitter(image, hue_shift=10, sat_mult=1.3):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
    hsv[..., 1] *= sat_mult
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

# 5. Heatmap effect
def apply_heatmap(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# 6. Low light simulation
def simulate_low_light(image, factor=0.3):
    return np.clip(image * factor, 0, 255).astype(np.uint8)

# 7. Geometric rotation
def rotate_image(image, angle=30):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, matrix, (w, h))
    return rotated_image

# 8. Gaussian noise
def add_gaussian_noise(image, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    return noisy_image

# Apply all effects
foggy_img = add_fog(image)
bright_contrast_warm_img = adjust_brightness_contrast_warmth(image)
shadow_img = add_shadow(image)
color_jittered_img = color_jitter(image)
heatmap_img = apply_heatmap(image)
low_light_img = simulate_low_light(image)
rotated_img = rotate_image(image)
noisy_img = add_gaussian_noise(image)

# Plotting
titles = ['Original', 'Fog Effect', 'Brightness/Contrast/Warmth', 'Shadow Injection',
          'Color Jitter', 'Heatmap Effect', 'Low Light Simulation', 'Geometric Rotation', 'Gaussian Noise']
images = [image, foggy_img, bright_contrast_warm_img, shadow_img,
          color_jittered_img, heatmap_img, low_light_img, rotated_img, noisy_img]

plt.figure(figsize=(20, 12))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(3, 3, i + 1)  # Adjusting to a 3x3 grid
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
