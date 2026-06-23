# 🚦 Helmet Violation Detection System

An AI-powered traffic surveillance pipeline that automatically detects motorcycle riders without helmets, captures full-frame violation screenshots, and extracts their **vehicle license plate number** — all in real-time.

---

## 📸 Sample Output

| Violation Screenshot |
|---|
| Full motorcycle + rider captured with license plate overlaid in red |

```
[VIOLATION] Rider ID 6 is riding WITHOUT A HELMET!
-> Detected License Plate: AP09 A 2658
-> Saved entire motorcycle with rider to: no_helmet_violations/rider_id_6.jpg
```

---

## 🧠 How It Works

```
Traffic Video
     │
     ▼
┌────────────────────────┐
│  Custom YOLOv8 Model   │  ← Detects "helmet" / "no-helmet" classes
│  (Helmet Detection)    │     with persistent tracking IDs
└────────────┬───────────┘
             │  Track ID + class per frame
             ▼
┌────────────────────────┐
│   Cross-Check Engine   │  ← Confirms violation only after 5+ frames
│   (State Machine)      │     with ≥60% no-helmet ratio (anti-false-positive)
└────────────┬───────────┘
             │  PENDING_OCR state
             ▼
┌────────────────────────┐
│  COCO YOLOv8n Model    │  ← Finds the Person + Motorcycle bounding boxes
│  (Person + Moto)       │     using intersection-over-area matching
└────────────┬───────────┘
             │  Best (closest/largest) motorcycle frame
             ▼
┌────────────────────────┐
│  EasyOCR Engine        │  ← Runs on motorcycle's bottom half (plate area)
│  (License Plate OCR)   │     with 2.5x upscaling + grayscale preprocessing
└────────────┬───────────┘
             │
             ▼
┌────────────────────────┐
│  Violation Screenshot  │  ← Full motorcycle + rider crop
│  + Plate Overlay       │     License plate drawn in red text on image
└────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Object Detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| Helmet Classification | Custom-trained YOLOv8n (50 epochs, 640px) |
| Person + Motorcycle Detection | YOLOv8n (COCO pretrained) |
| License Plate OCR | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| Video Processing | OpenCV (headless-compatible) |
| Language | Python 3.12 |

---

## 📁 Project Structure

```
flipkart_hackethon/
├── main.py                   # Main detection + violation pipeline
├── train.py                  # YOLOv8 custom training script
├── helmet_dataset.yaml       # Dataset config (helmet / no-helmet classes)
├── helmet_dataset/           # Training data (train/test splits)
│   ├── train/
│   └── test/
├── runs/detect/              # YOLO training run outputs
│   └── train-12/weights/
│       └── best.pt           # Best trained model weights
├── yolov8n.pt                # Base COCO model (auto-downloaded)
├── bike.mp4                  # Input traffic video
├── helmet_detection_output.mp4  # Annotated output video
└── no_helmet_violations/     # Saved screenshots of violations
    └── rider_id_<N>.jpg
```

---

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/flipkart_hackethon.git
cd flipkart_hackethon
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install ultralytics easyocr opencv-python
```

### 4. Add Model Weights

Place your trained `best.pt` file at:
```
runs/detect/train-12/weights/best.pt
```

> Or train your own model using `train.py` (see below).

---

## 🏋️ Train Your Own Model

```bash
python train.py
```

This trains a YOLOv8n model on the `helmet_dataset` for 50 epochs at 640px resolution. The best weights will be saved under `runs/detect/trainN/weights/best.pt`.

Dataset classes:
- `0` → `helmet`
- `1` → `no-helmet`

---

## ▶️ Run the Violation Detection Pipeline

```bash
source venv/bin/activate
python main.py
```

Or without activating the environment:

```bash
./venv/bin/python main.py
```

> Works fully **headless** — no display required. The pipeline gracefully skips `cv2.imshow` if running in a server/terminal-only environment.

---

## ⚙️ Configuration

Edit these variables at the top of `main.py`:

| Variable | Default | Description |
|---|---|---|
| `input_video_path` | `bike.mp4` | Path to input traffic video |
| `output_video_path` | `helmet_detection_output.mp4` | Path to annotated output video |
| `screenshot_dir` | `no_helmet_violations` | Folder to save violation screenshots |
| `MIN_FRAMES_TO_EVALUATE` | `5` | Minimum frames tracked before evaluating |
| `VIOLATION_THRESHOLD_RATIO` | `0.6` | Min ratio of no-helmet frames to flag a violation |

---

## 📊 Pipeline States

Each tracked rider goes through the following state machine:

```
TRACKING → PENDING_OCR → VERIFIED_VIOLATION
         ↘
           VERIFIED_CLEAN
```

| State | Description |
|---|---|
| `TRACKING` | Actively collecting helmet/no-helmet frame data |
| `PENDING_OCR` | Violation confirmed — waiting for the best frame to read the plate |
| `VERIFIED_VIOLATION` | Plate read, screenshot saved, violation logged |
| `VERIFIED_CLEAN` | Rider confirmed to be wearing a helmet |

---

## 📋 Output

### Terminal
```
[VIOLATION] Rider ID 6 is riding WITHOUT A HELMET!
-> Detected License Plate: AP09 A 2658
-> Saved entire motorcycle with rider to: no_helmet_violations/rider_id_6.jpg

Processing Pipeline Finished!
-> Total Unique Violations Logged: 1
```

### Screenshot
Saved to `no_helmet_violations/rider_id_<N>.jpg`:
- Shows the **entire motorcycle and the rider**
- License plate number overlaid in **red text** at the top-left corner

---

## 🧩 Key Design Decisions

- **Delayed OCR**: OCR is not run immediately upon detection. Instead, the system buffers the frame where the motorcycle appears **largest** (i.e., closest to camera), then runs OCR on that frame for best accuracy.
- **Anti-False-Positive**: A rider must appear without a helmet in ≥60% of at least 5 frames before being flagged — reducing spurious detections.
- **Dual-Model Architecture**: The custom helmet model handles classification; the COCO model handles spatial localization of the full motorcycle body.

---

## 📄 License

This project was built for the **Flipkart Grid Hackathon**. All rights reserved.
