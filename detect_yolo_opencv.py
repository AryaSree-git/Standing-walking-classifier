import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

# -----------------------------
# Default Configuration
# -----------------------------
BASE_DIR = Path(r"C:\Users\ARYA SREE ASHOK\OneDrive\Desktop\EyeRov")
DEFAULT_MODEL_PATH = BASE_DIR / "mobilenetv2_tf_results" / "mobilenetv2_best.keras"
YOLO_DIR = BASE_DIR / "yolo_weights"

YOLO_CFG_URL = "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg"
YOLO_WEIGHTS_URL = (
    "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights"
)

CLASS_NAMES = ["standing", "walking"]  # Matches alphabetical folder order from training
IMG_SIZE = (224, 224)
PERSON_CLASS_ID = 0  # COCO class 0 = person

# BGR colors for OpenCV
CLASS_COLORS = {
    "standing": (0, 200, 0),   # Green
    "walking": (255, 140, 0),  # Blue-orange
}


def ensure_yolo_files(yolo_dir: Path) -> tuple[Path, Path]:
    yolo_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = yolo_dir / "yolov4-tiny.cfg"
    weights_path = yolo_dir / "yolov4-tiny.weights"

    if not cfg_path.exists():
        print(f"Downloading {cfg_path.name}...")
        urllib.request.urlretrieve(YOLO_CFG_URL, str(cfg_path))
    if not weights_path.exists():
        print(f"Downloading {weights_path.name} (~23 MB)...")
        urllib.request.urlretrieve(YOLO_WEIGHTS_URL, str(weights_path))

    return cfg_path, weights_path


def load_yolo_net(cfg_path: Path, weights_path: Path):
    net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    layer_names = net.getLayerNames()
    out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, out_layers


def detect_people(
    frame: np.ndarray,
    net,
    out_layers: list[str],
    conf_thresh: float,
    nms_thresh: float = 0.45,
) -> list[tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(out_layers)

    boxes = []
    confidences = []

    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if class_id == PERSON_CLASS_ID and conf >= conf_thresh:
                cx, cy, bw, bh = det[0] * w, det[1] * h, det[2] * w, det[3] * h
                x = int(cx - bw / 2)
                y = int(cy - bh / 2)
                boxes.append([x, y, int(bw), int(bh)])
                confidences.append(conf)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)
    if len(indices) == 0:
        return []

    person_boxes = []
    for idx in np.array(indices).flatten():
        x, y, bw, bh = boxes[int(idx)]
        x1 = max(0, min(x, w - 1))
        y1 = max(0, min(y, h - 1))
        x2 = max(0, min(x + bw, w - 1))
        y2 = max(0, min(y + bh, h - 1))
        if x2 - x1 >= 20 and y2 - y1 >= 20:
            person_boxes.append((x1, y1, x2, y2))

    return person_boxes


def classify_crop(classifier: tf.keras.Model, crop_bgr: np.ndarray) -> tuple[str, float]:
    """Classify a single BGR person crop as standing or walking."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop_rgb, IMG_SIZE)
    # Do NOT divide by 255 here — mobilenetv2_best.keras already includes Rescaling(1/127.5, -1)
    inp = np.expand_dims(resized.astype(np.float32), axis=0)
    probs = classifier(inp, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx])


def draw_prediction(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    conf: float,
) -> None:
    color = CLASS_COLORS.get(label, (0, 255, 255))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label} ({conf * 100:.1f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    label_y = max(y1, th + 10)
    cv2.rectangle(frame, (x1, label_y - th - 10), (x1 + tw + 8, label_y + baseline - 4), color, -1)
    cv2.putText(frame, text, (x1 + 4, label_y - 5), font, scale, (255, 255, 255), thickness)


def process_frame(
    frame: np.ndarray,
    net,
    out_layers: list[str],
    classifier: tf.keras.Model,
    conf_thresh: float,
) -> np.ndarray:
    for x1, y1, x2, y2 in detect_people(frame, net, out_layers, conf_thresh):
        crop = frame[y1:y2, x1:x2]
        label, cls_conf = classify_crop(classifier, crop)
        draw_prediction(frame, x1, y1, x2, y2, label, cls_conf)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-PyTorch person detection (OpenCV DNN YOLOv4-tiny) + standing/walking classification."
    )
    parser.add_argument("--source", default="0", help="0 for webcam, or path to image/video.")
    parser.add_argument(
        "--classifier",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to trained mobilenetv2_best.keras model.",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO person confidence threshold.")
    parser.add_argument("--save", default="", help="Optional output image/video path.")
    args = parser.parse_args()

    cfg_path, weights_path = ensure_yolo_files(YOLO_DIR)
    print("Loading YOLOv4-tiny via OpenCV DNN (no PyTorch required)...")
    net, out_layers = load_yolo_net(cfg_path, weights_path)

    print(f"Loading MobileNetV2 classifier: {args.classifier}")
    classifier = tf.keras.models.load_model(args.classifier)

    source_str = args.source.strip()
    is_webcam = source_str.isdigit()
    source_path = None if is_webcam else Path(source_str)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Single image mode
    if source_path is not None and source_path.suffix.lower() in image_exts:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source_path}")
        annotated = process_frame(frame, net, out_layers, classifier, args.conf)
        if args.save:
            cv2.imwrite(args.save, annotated)
            print(f"Saved output image to: {args.save}")
        cv2.imshow("Standing vs Walking Detection", annotated)
        print("Press any key in the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Webcam / video mode
    cap = cv2.VideoCapture(int(source_str) if is_webcam else str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, fps_in, (width, height))

    prev_time = time.perf_counter()
    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = process_frame(frame, net, out_layers, classifier, args.conf)

        now = time.perf_counter()
        fps = 1.0 / (now - prev_time) if now > prev_time else 0.0
        prev_time = now
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        if writer is not None:
            writer.write(annotated)

        cv2.imshow("Standing vs Walking Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved output video to: {args.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
