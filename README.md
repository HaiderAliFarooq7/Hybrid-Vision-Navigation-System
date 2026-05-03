# Hybrid Vision-Based Navigation and Obstacle Avoidance System

This project is a real-time hybrid navigation system using OpenCV and YOLOv8.

It detects road lanes using classical image processing and detects obstacles using YOLOv8. Based on lane position and obstacle location, it gives movement decisions such as forward, left, right, slow, stop, avoid left, and avoid right.

## Features

- Lane detection using OpenCV
- Obstacle detection using YOLOv8
- Webcam input
- Video file input
- Network stream input
- Audio guidance
- Real-time display

## Technologies Used

- Python
- OpenCV
- NumPy
- PyTorch
- Ultralytics YOLOv8

## How to Run

Install required libraries:

```bash
pip install -r requirements.txt

Run the project:

python main.py
Input Options

Webcam:

run_system(0)

Video file:

run_system(r"videos\your_video.mp4")

Network stream:

run_system("http://your_ip_address/stream")
Commands

The system can generate:

forward
left
right
slow
stop
avoid left
avoid right