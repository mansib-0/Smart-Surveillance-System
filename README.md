# Smart Surveillance System

An AI-powered computer vision application for automated surveillance. It uses the YOLOv8 (You Only Look Once) object detection model to scan image or video frames in real-time, specifically looking for user-defined target objects like packages, people, or suspicious items.

## Features
- State-of-the-art Object Detection using `Ultralytics YOLOv8`.
- Web Interface via `Streamlit` for easy monitoring and demonstration.
- Configurable confidence thresholds and target filtering.
- Visual alert system when target objects are detected in the frame.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mansib-0/Smart-Surveillance-System.git
cd Smart-Surveillance-System
```

2. Create a virtual environment (optional):
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

*(Note: The application will automatically download the `yolov8n.pt` weights file on its first run.)*

## Usage

Run the dashboard:
```bash
streamlit run app.py
```
