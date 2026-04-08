# Healbot — Vision and Speech-Driven Service Robot

A customer-facing robotic system built on the **Quanser QArm** that listens to a user's spoken request, uses computer vision to identify available items, and autonomously retrieves the correct one.

Video link: https://youtu.be/xKzFN9P7FqU?si=os6ItwPOQRQfsVeg

## Overview

Healbot combines speech recognition, YOLO-based object detection, and LLM reasoning into a single intent-to-action pipeline:

```
Microphone input → Speech-to-text → GPT item selection → YOLO detection → QArm retrieval
```

The robot can identify and retrieve three items from a shelf:
- 💊 Pill Bottle (Ibuprofen)
- 💧 Water Bottle
- ⚡ Celsius Energy Drink

If the requested item is not detected or out of stock, the robot shakes its head to indicate it cannot fulfill the request.

## How It Works

1. **Speech Input** — The user speaks their request into a microphone. Google Speech Recognition converts it to text, with basic Spanish word support included.
2. **Vision** — A custom-trained YOLOv8 model captures a camera frame and detects which items are present on the shelf and their positions (left, center, right).
3. **LLM Reasoning** — The detected items and user request are sent to GPT-4o-mini, which selects the best matching item.
4. **Arm Control** — The QArm moves to the correct waypoint, grips the item using calibrated grip strength per item type, and delivers it to the drop-off point.

## Tech Stack

| Component | Tool |
|---|---|
| Object Detection | YOLOv8 (Ultralytics) |
| LLM Reasoning | OpenAI GPT-4o-mini |
| Speech Recognition | Google Speech Recognition (`speech_recognition`) |
| Computer Vision | OpenCV |
| Robot Control | Quanser QArm (`pal`, `hal`) |
| Language | Python |

## Setup

### Requirements

```bash
pip install ultralytics opencv-python openai speechrecognition numpy
```

> The `pal` and `hal` packages are Quanser-specific and require a licensed QArm hardware setup.

### Configuration

Before running, update the following in `Yolo_gpt_healbot.py`:

1. **YOLO model path** — Point to your trained weights:
   ```python
   model = YOLO(r"path/to/your/best.pt")
   ```

2. **OpenAI API key** — Insert your key in `get_best_item()`:
   ```python
   api_key="your-key-here"
   ```

### Run

```bash
python Yolo_gpt_healbot.py
```

The robot will home, prompt for speech input, scan the shelf, and retrieve the appropriate item.

## Notes

- The YOLO model was trained on a custom bottle detection dataset. Weights are not included in this repo.
- Item positions (left/center/right) are determined by pixel x-coordinate thresholds calibrated to the specific camera and shelf setup used.
- Grip strength and pickup height are tuned per item type for reliable grasping.
