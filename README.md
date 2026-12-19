# Human Activity Detection (`standing` vs `walking`)

Binary human activity classification using **MobileNetV2 (TensorFlow/Keras)** combined with **OpenCV DNN + YOLOv4-tiny** for real-time person detection and bounding-box labeling on webcams, videos, and images.

No PyTorch runtime is required for training or detection (`detect_yolo_opencv.py` runs purely on OpenCV DNN + TensorFlow).

---

## Results Summary (Test Set, n = 40)

| Metric | Score |
| :--- | ---: |
| Best Epoch | `9 / 15` |
| Training Accuracy (at best epoch) | `96.67%` |
| Validation Accuracy | `100.00%` |
| Test Accuracy | `100.00%` |
| Precision (macro / weighted) | `1.0000` |
| Recall (macro / weighted) | `1.0000` |
| F1-score (macro / weighted) | `1.0000` |
| ROC-AUC (`walking`) | `1.0000` |
| Specificity (`standing`) | `1.0000` |
| Training Time (CPU) | `20.10 s` |
| Inference Time (per image, batch = 1) | `114.12 ms` (`8.76 FPS`) |
| Model Size (`mobilenetv2_best.keras`) | `9.16 MB` |

> **Note:** The 200 extracted images were sampled from sequential frames inside the source Roboflow `train/` split. Random splitting can place nearby frames from the same scene in both `train/` and `test/`. For a stricter generalization check, evaluate `mobilenetv2_best.keras` on the untouched original `test/` split and on new real-world photos/videos.

### Training & Validation Curves
![Training and Validation Curves](mobilenetv2_tf_results/training_curves.png)

### Confusion Matrix
![Confusion Matrix](mobilenetv2_tf_results/confusion_matrix.png)

---

## Project Structure

```text
EyeRov/
├── Main.py                         # Train, validate, and evaluate MobileNetV2
├── detect_yolo_opencv.py           # OpenCV DNN (YOLOv4-tiny) + MobileNetV2 detection
├── requirements.txt                # Pinned dependencies (TF 2.15 + NumPy 1.26.4 + OpenCV 4.11)
├── split_manifest.csv              # Exact train/validation/test file mapping
├── README.md
├── .gitignore
├── train/                          # 60% split (60 standing + 60 walking)
│   ├── standing/
│   └── walking/
├── validation/                     # 20% split (20 standing + 20 walking)
│   ├── standing/
│   └── walking/
├── test/                           # 20% split (20 standing + 20 walking)
│   ├── standing/
│   └── walking/
├── standing/                       # Original 100 extracted standing images
├── walking/                        # Original 100 extracted walking images
├── yolo_weights/                   # Auto-downloaded on first run (~23 MB, gitignored)
│   ├── yolov4-tiny.cfg
│   └── yolov4-tiny.weights
└── mobilenetv2_tf_results/         # Saved model, plots, and JSON metrics
    ├── mobilenetv2_best.keras
    ├── training_curves.png
    ├── confusion_matrix.png
    └── metrics_summary.json
```

---

## Dataset

Extracted from the [Human Activity Detection (Roboflow Universe)](https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm) multiclass dataset (**CC BY 4.0**), filtered to single-label `standing` and `walking` classes using `_classes.csv`.

100 evenly spaced frames per class were selected from the source `train/` split (since source `valid/` had no `standing`/`walking` images and source `test/` had 98 `walking` images), then split with a stratified random split (`seed=42`):

| Split | `standing` | `walking` | Total | Share |
| :--- | ---: | ---: | ---: | ---: |
| `train/` | 60 | 60 | 120 | 60% |
| `validation/` | 20 | 20 | 40 | 20% |
| `test/` | 20 | 20 | 40 | 20% |

---

## Step-by-Step Setup & Integration

### Step 1: Clone the Repository
```powershell
git clone https://github.com/AryaSree-git/Standing-walking-classifier.git
cd Standing-walking-classifier
```

### Step 2: Create a Virtual Environment (Python 3.11 recommended)
```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install Dependencies
Use `python -m pip` (especially useful on Windows if `pip.exe` is restricted by Application Control):
```powershell
python -m pip install -r requirements.txt
```

> `requirements.txt` pins `tensorflow==2.15.0`, `numpy==1.26.4`, and `opencv-python==4.11.0.86` together to avoid NumPy 2.x incompatibilities (`AttributeError: _ARRAY_API not found`).

### Step 4: Update Project Paths (if cloning to a new folder)
Open both scripts and point the root folder variable to your local directory:
- In `Main.py`: update `DATA_DIR = Path(r"...")`
- In `detect_yolo_opencv.py`: update `BASE_DIR = Path(r"...")`

### Step 5: Train & Evaluate MobileNetV2
```powershell
python Main.py
```
This trains MobileNetV2 (frozen ImageNet backbone + custom classification head, 15 epochs, batch size 16) and saves:
- `mobilenetv2_tf_results/mobilenetv2_best.keras`
- `mobilenetv2_tf_results/training_curves.png`
- `mobilenetv2_tf_results/confusion_matrix.png`
- `mobilenetv2_tf_results/metrics_summary.json`

### Step 6: Run Real-Time YOLO + OpenCV Detection
First run automatically downloads `yolov4-tiny.cfg` and `yolov4-tiny.weights` (~23 MB) into `yolo_weights/`.

```powershell
# Webcam
python detect_yolo_opencv.py --source 0

# Single image (and save annotated result)
python detect_yolo_opencv.py --source path\to\image.jpg --save output.jpg

# Video file (and save annotated result)
python detect_yolo_opencv.py --source path\to\video.mp4 --save output.mp4

# Optional: adjust person detection confidence threshold
python detect_yolo_opencv.py --source 0 --conf 0.45
```
Press **`q`** to close the webcam/video window (or any key for a single image).

### Step 7: Embed the Trained Classifier in Another Python App
Use this snippet to classify a cropped BGR OpenCV image directly:

```python
import cv2
import numpy as np
import tensorflow as tf

CLASS_NAMES = ["standing", "walking"]
model = tf.keras.models.load_model("mobilenetv2_tf_results/mobilenetv2_best.keras")

def predict_activity(crop_bgr: np.ndarray) -> tuple[str, float]:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))
    # Do NOT divide by 255 — Rescaling(1/127.5, -1) is built into the saved model
    inp = np.expand_dims(resized.astype(np.float32), axis=0)
    probs = model(inp, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx])
```

---

## Push This Folder to GitHub

Run these commands inside your `EyeRov` folder after creating an empty repository on GitHub:

```powershell
git init
git add .
git commit -m "Add MobileNetV2 training, YOLOv4-tiny OpenCV detection, and results"
git branch -M main
git remote add origin https://github.com/AryaSree-git/Standing-walking-classifier.git
git push -u origin main
```

---

## Troubleshooting & GPU Notes

- **`pip.exe` blocked (`ApplicationFailedException`)**: use `python -m pip ...` instead.
- **`AttributeError: _ARRAY_API not found` with TensorFlow 2.15**: ensure `numpy==1.26.4` is installed (`python -m pip install "numpy==1.26.4"`).
- **`WinError 4551` on `torch\lib\c10.dll`**: Windows Application Control may block nightly PyTorch builds. `detect_yolo_opencv.py` avoids PyTorch completely via OpenCV DNN. If you later want YOLOv11/PyTorch on an **NVIDIA RTX 5060 (Blackwell `sm_120`)**, install stable CUDA 12.8 wheels (or use **WSL2 Ubuntu**):
  ```powershell
  python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  ```
- **TensorFlow shows `GPUs available: []` on Windows**: native Windows TensorFlow builds after 2.10 are CPU-only. Use **WSL2 (Ubuntu)** for TensorFlow GPU acceleration.
- **Laptop lag during training/detection**: keep the laptop plugged in (battery mode throttles CPU/GPU) and close heavy background apps during CPU training.

---

## License & Attribution

Dataset images originate from [Human Activity Detection on Roboflow Universe](https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm) under **CC BY 4.0**.
