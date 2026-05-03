# Hybrid Vision-Based Navigation and Obstacle Avoidance System

A real-time computer vision project that combines **classical image processing** and **deep learning** for lane detection, obstacle detection, and navigation decision-making.

The system uses **OpenCV** for lane detection and **YOLOv8** for obstacle detection. It processes video input frame by frame and generates movement commands such as **forward**, **left**, **right**, **slow**, **stop**, **avoid left**, and **avoid right**.

---

## Project Overview

This project was developed as a Digital Image Processing project. The main idea is to build a hybrid vision-based navigation system that can detect road lanes, identify obstacles, and make simple movement decisions in real time.

Instead of depending on only one technique, this project combines:

- Classical image processing for lane detection
- YOLOv8 deep learning model for obstacle detection
- Rule-based decision logic for navigation commands
- Audio feedback for assistive guidance

The system can be tested using a webcam, a saved video file, or a network camera stream.

---

## Key Features

- Real-time lane detection using OpenCV
- Obstacle detection using YOLOv8
- Supports webcam input
- Supports video file input
- Supports network stream input, such as ESP32-CAM or IP camera
- Audio guidance for movement commands
- Decision-making based on lane center and obstacle position
- Visual output with lane lines, bounding boxes, and navigation text
- Extendable for smart glasses and assistive navigation systems

---

## Technologies Used

- Python
- OpenCV
- NumPy
- PyTorch
- Ultralytics YOLOv8
- Winsound
- Threading

---

## System Workflow

```text
Video Input
     ↓
Frame Capture
     ↓
Lane Detection using OpenCV
     ↓
Obstacle Detection using YOLOv8
     ↓
Lane Center and Obstacle Analysis
     ↓
Decision-Making Module
     ↓
Visual Output + Audio Guidance
```

---

## Input Sources

The system supports three types of input sources:

### 1. Webcam Input

```python
run_system(0)
```

### 2. Video File Input

```python
run_system(r"videos\your_video.mp4")
```

### 3. Network Stream Input

```python
run_system("http://your_ip_address/stream")
```

---

## Navigation Commands

The system can generate the following commands:

| Condition | Command |
|---|---|
| Path is clear | forward |
| Lane is shifting left | left |
| Lane is shifting right | right |
| Object is moderately close | slow |
| Object is directly close | stop |
| Obstacle on left | avoid right |
| Obstacle on right | avoid left |

---

## Lane Detection Method

Lane detection is performed using classical image processing techniques:

1. Grayscale conversion
2. Gaussian blur
3. Canny edge detection
4. HSV color masking for white and yellow lanes
5. Region of Interest selection
6. Hough Line Transform
7. Lane center calculation
8. Lane center smoothing

---

## Obstacle Detection Method

Obstacle detection is performed using **YOLOv8 Nano**.

The system focuses on road-relevant classes such as:

- person
- car
- truck
- bus
- motorcycle
- bicycle

Detected objects are analyzed based on their bounding box position and size. Larger bounding boxes are treated as closer obstacles.

---

## Project Structure

```text
Project/
├── audio/
│   ├── avoid_left.wav
│   ├── avoid_right.wav
│   ├── forward.wav
│   ├── left.wav
│   ├── right.wav
│   ├── slow.wav
│   └── stop.wav
│
├── main.py
├── test.py
├── audiofilecreated.py
├── yolov8n.pt
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/HaiderAliFarooq7/Hybrid-Vision-Navigation-System.git
```

Move into the project folder:

```bash
cd Hybrid-Vision-Navigation-System
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the main Python file:

```bash
python main.py
```

Make sure your audio files are inside the `audio` folder.

---

## Output

The system displays:

- Final output frame
- Detected lane lines
- YOLO bounding boxes
- Lane center marker
- Vehicle center marker
- Obstacle state
- Navigation command
- Debug windows for grayscale, edges, color mask, and lane ROI

---

## Assistive Smart Glasses Extension

This project can also be extended into a wearable assistive system for visually impaired users.

A camera mounted on smart glasses, such as an ESP32-CAM, can stream video to a computer or small processing device. The system can then process the video and provide audio guidance through earphones.

Example use cases:

- Obstacle warning
- Directional guidance
- Path following
- Smart glasses navigation support

---

## Limitations

- Lane detection may be affected by poor lighting
- Shadows and road texture can create false edges
- YOLO accuracy depends on camera quality and lighting
- Distance estimation is approximate because it uses bounding box size
- The system does not control an actual vehicle
- CPU-only detection may be slower than GPU-based detection

---

## Future Improvements

- Add depth estimation for better distance measurement
- Add OCR for road signs and text
- Deploy on Raspberry Pi or NVIDIA Jetson Nano
- Improve night-time performance
- Add GPS support
- Build Android app integration
- Design a compact wearable hardware version

---

## Authors

- Haider Ali
- M Ahmad
- Meerab Mudassir

---

## Course Information

**Course:** Digital Image Processing  
**Department:** Computer & Software Engineering  
**Institute:** College of E&ME, NUST
