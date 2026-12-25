
# AI-Based Smoke Detection System

An AI-powered computer vision project that uses YOLOv5, PyTorch, and OpenCV to detect smoke from live camera feeds. The system identifies potential smoke regions, displays detection results, and supports alert generation and image capture for monitoring purposes.

## Overview

Smoke detection is an important part of early-warning and monitoring systems. This project explores the use of deep learning and real-time computer vision to identify smoke in camera footage.

The application uses a YOLOv5-based detection pipeline with OpenCV for camera input and image processing. Additional modules support audio alerts and saving images when smoke is detected.

## Key Features

- **Real-Time Camera Input:** Captures video through a webcam.
- **YOLOv5 Detection:** Uses a YOLOv5 model for object detection.
- **Visual Detection Results:** Displays bounding boxes and confidence scores.
- **Audio Alert:** Supports an alarm when smoke is detected.
- **Image Capture:** Saves images of detected smoke for later review.
- **Configurable Detection:** Allows adjustment of the confidence threshold and alert intervals.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| YOLOv5 | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Camera access and image processing |
| Pandas | Data handling |
| Playsound | Audio alert functionality |

## Project Structure

```text
Smoke-detection-model/
│
├── detect.py
├── train.py
├── step1_camera.py
├── step2_torch_test.py
├── step3_yolo_load.py
├── step4_smoke_camera.py
├── step5_alarm_smoke.py
├── step6_save_smoke_images.py
├── yolov5s.pt
├── pyproject.toml
├── LICENSE
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/daminisaikia13342/Smoke-detection-model.git
cd Smoke-detection-model
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install the required Python packages:

```bash
pip install opencv-python pandas playsound
```

Install PyTorch according to your system configuration using the official installation guide:

https://pytorch.org/get-started/locally/

### 4. Run the Project

Run the scripts individually depending on the functionality you want to test.

**Test camera access:**

```bash
python step1_camera.py
```

**Test PyTorch:**

```bash
python step2_torch_test.py
```

**Test YOLOv5 model loading:**

```bash
python step3_yolo_load.py
```

**Run live smoke detection:**

```bash
python step4_smoke_camera.py
```

**Run smoke detection with audio alerts:**

```bash
python step5_alarm_smoke.py
```

**Run smoke detection with image saving:**

```bash
python step6_save_smoke_images.py
```

## Model Weights

The repository includes `yolov5s.pt`, which is a general-purpose pretrained YOLOv5 model.

The smoke-detection scripts also expect a custom-trained model checkpoint named `best.pt`:

- `step4_smoke_camera.py` expects it inside the `models/` directory.
- `step5_alarm_smoke.py` and `step6_save_smoke_images.py` expect it in the project root directory.

The custom checkpoint must be obtained separately and placed in the expected location before running these scripts. The general-purpose `yolov5s.pt` file is not a substitute for a custom smoke-detection checkpoint.

## Configuration

The detection scripts use configurable parameters, including:

| Parameter | Default Value | Description |
|---|---:|---|
| Confidence Threshold | 0.4 | Minimum confidence for a detection |
| Alarm Interval | 5 seconds | Minimum interval between audio alerts |
| Image Capture Interval | 5 seconds | Minimum interval between saved images |

These values can be adjusted in the respective Python scripts.

## Applications

Potential applications of this project include:

- Fire and smoke monitoring.
- Indoor and outdoor surveillance.
- Camera-based environmental monitoring.
- Computer vision research and experimentation.
- Prototype early-warning systems.

## Limitations

- Detection performance depends on the quality and accuracy of the trained model.
- Lighting, camera quality, distance, and environmental conditions can affect results.
- A compatible custom-trained smoke-detection checkpoint is required for the smoke-specific detection scripts.
- This project is an experimental prototype and should not replace certified smoke detectors, fire alarms, or professional fire-safety systems.

## Acknowledgements

This project builds upon the work and open-source tools provided by:

- [YOLOv5](https://github.com/ultralytics/yolov5)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)

## License

This project is distributed under the license included in this repository. Please also review the licensing terms of the third-party libraries and models used.
