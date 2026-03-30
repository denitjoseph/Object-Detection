# ObjectDetect AI — Setup Guide

ObjectDetect AI is a high-performance web-based application built with Flask and YOLOv8 for real-time object detection. It features a modern interface, live webcam streaming, and detailed detection analytics.

## Features
- **Real-time Detection**: High-speed object detection from images and live webcam feeds.
- **Adjustable Confidence**: Fine-tune detection accuracy with a dynamic threshold slider.
- **Detailed Analytics**: View inference time and object counts for each detection.
- **Modern UI**: Clean, dark-mode professional interface with responsive design.


## Project Structure

```
object-detection/
├── app.py                  ← Flask backend (Python)
├── requirements.txt        ← Python dependencies
├── templates/
│   └── index.html          ← Main HTML page
├── static/
│   ├── css/style.css       ← Dark pro stylesheet
│   └── js/app.js           ← Frontend JavaScript
└── uploads/                ← Temp folder (auto-created)
```

## Quick Start

### 1. Install Python (3.9+)
Download from https://python.org

### 2. Create a virtual environment
```bash
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> Note: YOLOv8 model (yolov8n.pt) downloads automatically on first run (~6 MB)

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

## Features
- Upload image → bounding boxes drawn on result
- Adjustable confidence threshold slider
- Webcam live detection stream (MJPEG)
- Detects 80 object classes (COCO dataset)
- Inference time shown in ms

## API Endpoint
POST /detect
- Form field: `file` (image)
- Form field: `confidence` (float, 0.0–1.0)
- Returns JSON with base64 image + detections list

## Changing the Model
In app.py, line 12:
```python
model = YOLO('yolov8n.pt')   # nano (fastest)
model = YOLO('yolov8s.pt')   # small
model = YOLO('yolov8m.pt')   # medium (more accurate)
model = YOLO('yolov8l.pt')   # large
model = YOLO('yolov8x.pt')   # xlarge (most accurate)
```
