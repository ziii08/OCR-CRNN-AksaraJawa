#!/usr/bin/env python3
"""
Compare inference results and speed between:
1. Full Keras model (.keras) -> runs on GPU (if CUDA/GPU is configured on laptop/server)
2. TFLite model (.tflite) -> runs on CPU
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Models and Labels
KERAS_MODEL_PATH = PROJECT_ROOT / "model" / "saved" / "jawa" / "aksara_crnn.keras"
TFLITE_MODEL_PATH = PROJECT_ROOT / "model" / "saved" / "jawa" / "aksara_crnn.tflite"
LABELS_PATH = PROJECT_ROOT / "model" / "saved" / "jawa" / "labels.json"

TESTING_DIR = PROJECT_ROOT.parent / "testing"
if not TESTING_DIR.exists():
    TESTING_DIR = PROJECT_ROOT / "testing"

TEST_IMAGES = sorted([
    p for p in TESTING_DIR.glob("*")
    if p.suffix.lower() in {".png", ".jpeg", ".jpg"} and not p.name.startswith("debug_")
])


def preprocess_image(image_path: str) -> np.ndarray:
    """Standard preprocessing to 256x64 white-on-black."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # Determine background color
    h, w = img.shape
    strip_w = max(2, min(20, int(w * 0.05)))
    strip_h = max(2, min(20, int(h * 0.05)))
    edge_pixels = []
    for y in range(h):
        for x in range(w):
            if y < strip_h or y >= h - strip_h or x < strip_w or x >= w - strip_w:
                edge_pixels.append(img[y, x])
    edge_avg = np.mean(edge_pixels) if edge_pixels else 128.0
    background_is_bright = edge_avg > 128

    # Otsu
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = np.mean(img[img == thresh])

    # Normalize
    normalized = np.zeros_like(img, dtype=np.uint8)
    if background_is_bright:
        normalized[img <= otsu] = 255
    else:
        normalized[img >= otsu] = 255

    # Crop to active bounding box
    coords = np.argwhere(normalized > 15)
    if coords.size == 0:
        return np.zeros((64, 256), dtype=np.float32)

    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)

    cropped = normalized[min_y:max_y+1, min_x:max_x+1]
    crop_h, crop_w = cropped.shape

    # Resize keeping aspect ratio, pad to 256x64 canvas
    canvas = np.zeros((64, 256), dtype=np.uint8)
    scale = 32.0 / crop_h
    if crop_w * scale > 240:
        scale = 240.0 / crop_w

    new_w = int(crop_w * scale)
    new_h = int(crop_h * scale)

    if new_w > 0 and new_h > 0:
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        start_x = (256 - new_w) // 2
        start_y = (64 - new_h) // 2
        canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized

    return canvas.astype(np.float32) / 255.0


def decode_predictions(predictions: np.ndarray, labels: list, label_to_char: dict) -> tuple:
    """Greedy CTC Decode."""
    num_timesteps, num_classes = predictions.shape
    blank_idx = num_classes - 1

    decoded = []
    confidences = []
    prev = -1

    for t in range(num_timesteps):
        max_idx = int(np.argmax(predictions[t]))
        max_val = float(predictions[t][max_idx])

        if max_idx != blank_idx:
            if max_idx != prev:
                decoded.append(max_idx)
                confidences.append(max_val)
            elif decoded and max_val > confidences[-1]:
                confidences[-1] = max_val
        prev = max_idx

    predicted_labels = [labels[idx] for idx in decoded]
    predicted_unicode = "".join([label_to_char.get(lbl, lbl) for lbl in predicted_labels])
    return predicted_unicode, predicted_labels


def main():
    print("=" * 80)
    print(" GPU (Keras) vs CPU (TFLite) OCR Prediction Comparison ")
    print("=" * 80)

    if not TFLITE_MODEL_PATH.exists():
        print(f"Error: TFLite model not found at {TFLITE_MODEL_PATH}")
        sys.exit(1)

    if not KERAS_MODEL_PATH.exists():
        print(f"Error: Keras model (.keras) not found at {KERAS_MODEL_PATH}")
        print("Please train first or make sure you downloaded aksara_crnn.keras to:")
        print(f"  {KERAS_MODEL_PATH}")
        sys.exit(1)

    # Load labels
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        label_data = json.load(f)
    labels = label_data["class_names"]
    label_to_char = label_data.get("label_to_char", {})

    # 1. Load Keras Model (runs on GPU if available)
    import tensorflow as tf
    print("\nLoading Keras Model (.keras)...")
    # Verify if GPU is available
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPU device detected: {gpus[0].name}. Keras will run on GPU!")
    else:
        print("No GPU detected for TensorFlow. Keras will run on CPU.")

    start_load = time.time()
    keras_model = tf.keras.models.load_model(str(KERAS_MODEL_PATH))
    print(f"Loaded Keras model in {time.time() - start_load:.2f} seconds.")

    # 2. Load TFLite Model (runs on CPU)
    print("\nLoading TFLite Model (.tflite)...")
    start_load = time.time()
    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_MODEL_PATH))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"Loaded TFLite model in {time.time() - start_load:.2f} seconds.")

    if not TEST_IMAGES:
        print("\nNo test images found in testing directory. Exiting.")
        sys.exit(0)

    # 3. Test on images
    for img_path in TEST_IMAGES:
        print("\n" + "-" * 80)
        print(f"Image: {img_path.name}")
        print("-" * 80)

        preprocessed = preprocess_image(str(img_path))
        input_data = preprocessed.reshape(1, 64, 256, 1)

        # --- Inference Keras (GPU) ---
        t0 = time.time()
        # First call is slow due to graph compiling, so we do one warm-up
        _ = keras_model.predict(input_data, verbose=0)
        t_warmup = time.time() - t0
        
        t0 = time.time()
        keras_preds = keras_model.predict(input_data, verbose=0)[0]
        keras_time = (time.time() - t0) * 1000
        
        keras_unicode, keras_labels = decode_predictions(keras_preds, labels, label_to_char)

        # --- Inference TFLite (CPU) ---
        t0 = time.time()
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        tflite_preds = interpreter.get_tensor(output_details[0]['index'])[0]
        tflite_time = (time.time() - t0) * 1000
        
        # If output shape of TFLite has softmax applied, we decode directly
        tflite_unicode, tflite_labels = decode_predictions(tflite_preds, labels, label_to_char)

        # Print Comparison
        print(f"  [GPU / Keras]  Prediction: {keras_unicode} (labels: {keras_labels})")
        print(f"  [GPU / Keras]  Inference Time: {keras_time:.2f} ms")
        print()
        print(f"  [CPU / TFLite] Prediction: {tflite_unicode} (labels: {tflite_labels})")
        print(f"  [CPU / TFLite] Inference Time: {tflite_time:.2f} ms")
        print()
        
        match = keras_unicode == tflite_unicode
        print(f"  Prediction Match: {'YES ✓' if match else 'NO ✗'}")

    print("=" * 80)


if __name__ == "__main__":
    main()
