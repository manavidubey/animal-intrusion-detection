# Animal Intrusion Detector

A computer vision-based system for detecting and monitoring animal intrusions using YOLOv8 object detection. This project provides both real-time video detection and image-based detection capabilities with a user-friendly Streamlit interface.

## Features

- **Real-time Animal Detection**: Detect animals in live video streams
- **Image-based Detection**: Upload and analyze images for animal detection
- **Multiple Detection Models**: Support for YOLOv8 and YOLOv11 models
- **Data Augmentation**: Tools for enhancing training datasets
- **Precision Testing**: Comprehensive testing framework for model accuracy
- **Alarm System**: Audio alerts for detected intrusions
- **Web Interface**: Streamlit-based user interface for easy interaction

## Project Structure

```
animal_intrusion_detector/
├── a.py                      # Streamlit web interface
├── final.py                  # Main detection application
├── train.py                  # Model training script
├── video.py                  # Video processing utilities
├── image.py                  # Image processing utilities
├── data_aug.py              # Data augmentation tools
├── image_detector.py        # Image detection module
├── samplecode.py            # Sample implementation
├── alarm.mp3                # Alarm sound file
├── yolo12n.pt              # YOLOv12 nano model
├── yolo11n.pt              # YOLOv11 nano model
├── Animals-dataset-new-1/   # Training dataset
├── Wild-6/                  # Additional dataset
├── Tigers.v2i.yolov11/      # Tiger-specific dataset
├── results/                 # Detection results
├── incorrect_predictions/   # Error analysis
├── correction_data/         # Data correction tools
└── test precision/          # Precision testing
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/animal_intrusion_detector.git
   cd animal_intrusion_detector
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv myenv
   # On Windows
   myenv\Scripts\activate
   # On macOS/Linux
   source myenv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLO models** (if not included):
   ```bash
   # The models will be automatically downloaded on first use
   # or you can manually download them from Ultralytics
   ```

## Usage

### Web Interface (Streamlit)

Run the Streamlit application:
```bash
streamlit run a.py
```

This will open a web interface where you can:
- Upload images for detection
- View detection results
- Download annotated images

### Command Line Usage

For real-time video detection:
```bash
python final.py
```

For training custom models:
```bash
python train.py
```

For data augmentation:
```bash
python data_aug.py
```

## Dependencies

- Python 3.8+
- OpenCV
- Ultralytics (YOLOv8)
- Streamlit
- PIL (Pillow)
- NumPy
- PyTorch

## Model Information

The project uses pre-trained YOLO models:
- **YOLOv12 Nano**: Fast and efficient for real-time detection
- **YOLOv11 Nano**: Alternative model for comparison

## Dataset

The project includes datasets for:
- General animal detection
- Wild animal classification
- Tiger-specific detection

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Ultralytics for YOLOv8 implementation
- OpenCV for computer vision capabilities
- Streamlit for the web interface framework

## Support

For questions and support, please open an issue on GitHub or contact the maintainers. 