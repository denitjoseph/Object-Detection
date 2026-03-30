import os
import time
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

# Load YOLOv8 model (downloads automatically on first run)
model = YOLO('yolov8n.pt')

# Class colors for bounding boxes (BGR for OpenCV)
CLASS_COLORS = [
    (0, 255, 136),   # green
    (99, 102, 241),  # purple
    (245, 158, 11),  # amber
    (239, 68, 68),   # red
    (59, 130, 246),  # blue
    (236, 72, 153),  # pink
    (16, 185, 129),  # teal
    (251, 191, 36),  # yellow
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_color(class_id):
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]

def run_detection(image_path, confidence=0.5):
    """Run YOLO detection on an image file."""
    img = cv2.imread(image_path)
    if img is None:
        return None, []

    start = time.time()
    results = model(img, conf=confidence)[0]
    inference_ms = round((time.time() - start) * 1000)

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = get_color(cls_id)

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        text = f"{label} {conf*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(img, text, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        detections.append({
            'label': label,
            'confidence': round(conf * 100, 1),
            'bbox': [x1, y1, x2, y2],
            'color': '#{:02x}{:02x}{:02x}'.format(color[2], color[1], color[0])
        })

    # Encode annotated image to base64
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    return img_b64, detections, inference_ms

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400

    confidence = float(request.form.get('confidence', 0.5))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        img_b64, detections, inference_ms = run_detection(filepath, confidence)
        if img_b64 is None:
            return jsonify({'error': 'Could not read image'}), 400

        # Group duplicates
        summary = {}
        for d in detections:
            lbl = d['label']
            if lbl not in summary:
                summary[lbl] = {'label': lbl, 'count': 0,
                                 'max_conf': 0, 'color': d['color']}
            summary[lbl]['count'] += 1
            summary[lbl]['max_conf'] = max(summary[lbl]['max_conf'], d['confidence'])

        avg_conf = round(sum(d['confidence'] for d in detections) / len(detections), 1) if detections else 0

        return jsonify({
            'image': img_b64,
            'detections': detections,
            'summary': list(summary.values()),
            'count': len(detections),
            'avg_confidence': avg_conf,
            'inference_ms': inference_ms,
            'model': 'YOLOv8n'
        })
    finally:
        os.remove(filepath)

# Optional: webcam stream (MJPEG)
camera = None
latest_webcam_stats = {
    'detections': [],
    'summary': [],
    'count': 0,
    'avg_confidence': 0,
    'inference_ms': 0
}

def generate_frames(confidence=0.5):
    global camera, latest_webcam_stats
    camera = cv2.VideoCapture(0)
    while True:
        success, frame = camera.read()
        if not success:
            break
            
        start = time.time()
        results = model(frame, conf=confidence, imgsz=320, verbose=False)[0]
        inference_ms = round((time.time() - start) * 1000)
        
        detections = []
        summary = {}
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = get_color(cls_id)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf*100:.0f}%"
            cv2.putText(frame, text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                        
            # Record detection
            hex_color = '#{:02x}{:02x}{:02x}'.format(color[2], color[1], color[0])
            detections.append({
                'label': label,
                'confidence': round(conf * 100, 1),
                'bbox': [x1, y1, x2, y2],
                'color': hex_color
            })

            if label not in summary:
                summary[label] = {'label': label, 'count': 0, 'max_conf': 0, 'color': hex_color}
            summary[label]['count'] += 1
            summary[label]['max_conf'] = max(summary[label]['max_conf'], round(conf * 100, 1))
            
        avg_conf = round(sum(d['confidence'] for d in detections) / len(detections), 1) if detections else 0
        
        latest_webcam_stats = {
            'detections': detections,
            'summary': list(summary.values()),
            'count': len(detections),
            'avg_confidence': avg_conf,
            'inference_ms': inference_ms
        }
            
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

@app.route('/webcam_feed')
def webcam_feed():
    conf = float(request.args.get('conf', 0.5))
    return Response(generate_frames(conf),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/webcam_stats')
def webcam_stats():
    return jsonify(latest_webcam_stats)

@app.route('/stop_webcam', methods=['POST'])
def stop_webcam():
    global camera
    if camera:
        camera.release()
        camera = None
    return jsonify({'status': 'stopped'})

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True, port=5000)
