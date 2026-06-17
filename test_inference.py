#!/usr/bin/env python3
"""
Quick inference test for the newly trained Jawa CRNN+CTC OCR model.
Tests on real-world images with different color schemes to verify robustness.
Replicates the Flutter app's preprocessing pipeline in Python.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from collections import deque

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.characters import ScriptVocab

# Paths
MODEL_PATH = PROJECT_ROOT / "model" / "saved" / "jawa" / "aksara_crnn.tflite"
LABELS_PATH = PROJECT_ROOT / "model" / "saved" / "jawa" / "labels.json"

TESTING_DIR = PROJECT_ROOT.parent / "testing"
if not TESTING_DIR.exists():
    TESTING_DIR = PROJECT_ROOT / "testing"

TEST_IMAGES = sorted([
    p for p in TESTING_DIR.glob("*")
    if p.suffix.lower() in {".png", ".jpeg", ".jpg"} and not p.name.startswith("debug_")
])



def otsu_threshold(image: np.ndarray) -> int:
    """Compute Otsu's threshold for a grayscale image."""
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    total = image.size
    
    current_max = 0.0
    threshold = 0
    
    sum_back = 0
    weight_back = 0
    
    total_sum = sum(i * hist[i] for i in range(256))
    
    for i in range(256):
        weight_back += hist[i]
        if weight_back == 0:
            continue
        weight_fore = total - weight_back
        if weight_fore == 0:
            break
        
        sum_back += i * hist[i]
        mean_back = sum_back / weight_back
        mean_fore = (total_sum - sum_back) / weight_fore
        
        var_between = weight_back * weight_fore * (mean_back - mean_fore) ** 2
        
        if var_between > current_max:
            current_max = var_between
            threshold = i
            
    return threshold


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Replicate the Flutter preprocessing pipeline:
    1. Load and convert to grayscale
    2. Edge average sampling for background color check
    3. Otsu thresholding
    4. Binarization and normalization
    5. BFS border clearing
    6. Crop and resize to 256x32 canvas
    """
    # 1. Load and convert to grayscale
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    print(f"  Loaded: {w}x{h} grayscale")

    # 2. Determine background color using edge sampling
    strip_w = max(2, min(20, int(w * 0.05)))
    strip_h = max(2, min(20, int(h * 0.05)))
    
    edge_pixels = []
    for y in range(h):
        for x in range(w):
            if y < strip_h or y >= h - strip_h or x < strip_w or x >= w - strip_w:
                edge_pixels.append(gray[y, x])
    edge_avg = np.mean(edge_pixels) if edge_pixels else 128.0
    background_is_bright = edge_avg > 128
    print(f"  Edge average: {edge_avg:.1f}, background is bright: {background_is_bright}")

    # 3. Compute Otsu's threshold
    otsu = otsu_threshold(gray)
    print(f"  Otsu threshold: {otsu}")

    # 4. Normalize
    normalized = np.zeros_like(gray, dtype=np.uint8)
    if background_is_bright:
        for y in range(h):
            for x in range(w):
                v = gray[y, x]
                if v <= otsu:
                    normalized[y, x] = int(np.clip(255 - (int(v) * 255 // (otsu + 1)), 0, 255))
    else:
        for y in range(h):
            for x in range(w):
                v = gray[y, x]
                if v >= otsu:
                    normalized[y, x] = int(np.clip((int(v) - otsu) * 255 // (255 - otsu + 1), 0, 255))

    # 5. Border clearing using BFS
    if h >= 200:
        binary_mask = normalized > 25
        visited = np.zeros_like(binary_mask, dtype=bool)
        queue = deque()

        for x in range(w):
            if binary_mask[0, x]:
                queue.append((0, x))
                visited[0, x] = True
            if binary_mask[h-1, x]:
                queue.append((h-1, x))
                visited[h-1, x] = True
        for y in range(1, h-1):
            if binary_mask[y, 0]:
                queue.append((y, 0))
                visited[y, 0] = True
            if binary_mask[y, w-1]:
                queue.append((y, w-1))
                visited[y, w-1] = True

        while queue:
            cy, cx = queue.popleft()
            binary_mask[cy, cx] = False
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and binary_mask[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        normalized[~binary_mask] = 0

    # 6. Crop to active bounding box
    active = normalized > 15
    coords = np.argwhere(active)
    if coords.size == 0:
        print("  WARNING: No active pixels found!")
        return np.zeros((64, 256), dtype=np.float32)

    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)

    padding = 4
    min_x = max(0, min_x - padding)
    min_y = max(0, min_y - padding)
    max_x = min(w - 1, max_x + padding)
    max_y = min(h - 1, max_y + padding)

    cropped = normalized[min_y:max_y+1, min_x:max_x+1]
    crop_h, crop_w = cropped.shape
    print(f"  Cropped to: {crop_w}x{crop_h} at ({min_x},{min_y})")

    # 7. Resize keeping aspect ratio, pad to 256x64 canvas
    canvas = np.zeros((64, 256), dtype=np.uint8)
    scale = 52.0 / crop_h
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



def run_inference(model_path: str, image: np.ndarray, labels: list, label_to_char: dict, vocab) -> tuple:
    """Run TFLite inference on preprocessed image."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"  Model input shape: {input_details[0]['shape']}")
    print(f"  Model output shape: {output_details[0]['shape']}")

    # Prepare input: [1, 64, 256, 1]
    input_data = image.reshape(1, 64, 256, 1).astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]  # [timesteps, num_classes+1]
    num_timesteps, num_output_classes = output.shape
    num_classes = len(labels)
    blank_idx = num_classes

    print(f"  Output shape: {num_timesteps}x{num_output_classes} (blank_idx={blank_idx})")

    # CTC Greedy Decoding
    decoded = []
    confidences = []
    prev = -1

    for t in range(num_timesteps):
        max_idx = int(np.argmax(output[t]))
        max_val = float(output[t][max_idx])

        if max_idx != blank_idx:
            if max_idx != prev:
                decoded.append(max_idx)
                confidences.append(max_val)
            elif decoded and max_val > confidences[-1]:
                confidences[-1] = max_val
        prev = max_idx

    # Convert to labels
    predicted_labels = [labels[idx] for idx in decoded]
    predicted_unicode = "".join([label_to_char.get(lbl, lbl) for lbl in predicted_labels])

    return predicted_labels, confidences, predicted_unicode


def transliterate_jawa(labels: list) -> str:
    """Transliterate Jawa label sequence to Latin text."""
    consonants = {'ha', 'na', 'ca', 'ra', 'ka', 'da', 'ta', 'sa', 'wa', 'la',
                  'pa', 'dha', 'ja', 'ya', 'nya', 'ma', 'ga', 'ba', 'tha', 'nga'}

    result = []
    i = 0
    while i < len(labels):
        current = labels[i]
        if current in consonants:
            syllable = current
            # Look ahead for diacritics
            if i + 1 < len(labels):
                nxt = labels[i + 1]
                if nxt == 'wulu':
                    syllable = syllable[:-1] + 'i'; i += 1
                elif nxt == 'suku':
                    syllable = syllable[:-1] + 'u'; i += 1
                elif nxt == 'taling':
                    syllable = syllable[:-1] + 'e'; i += 1
                elif nxt == 'pepet':
                    syllable = syllable[:-1] + 'e'; i += 1
                elif nxt == 'pangkon':
                    syllable = syllable[:-1]; i += 1

            # Final consonants
            if i + 1 < len(labels):
                nxt = labels[i + 1]
                if nxt == 'cecak':
                    syllable += 'ng'; i += 1
                elif nxt == 'layar':
                    syllable += 'r'; i += 1
                elif nxt == 'wignyan':
                    syllable += 'h'; i += 1

            # Special "ha" -> "a"
            if syllable == 'ha': syllable = 'a'
            elif syllable == 'hi': syllable = 'i'
            elif syllable == 'hu': syllable = 'u'
            elif syllable == 'he': syllable = 'e'

            result.append(syllable)
        elif current.startswith('angka_'):
            result.append(current.split('_')[1])
        i += 1

    return ''.join(result)


def main():
    print("=" * 70)
    print(" AKSARA JAWA OCR INFERENCE TEST")
    print("=" * 70)

    # Check model exists
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}")
        sys.exit(1)

    model_size = MODEL_PATH.stat().st_size
    print(f"Model: {MODEL_PATH} ({model_size / 1024:.1f} KB)")

    # Load labels
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        label_data = json.load(f)

    labels = label_data["class_names"]
    label_to_char = label_data.get("label_to_char", {})
    print(f"Labels: {len(labels)} classes")

    vocab = ScriptVocab("jawa")

    print()
    for img_path in TEST_IMAGES:
        print("-" * 70)
        print(f"Testing: {img_path.name}")
        print("-" * 70)

        if not img_path.exists():
            print(f"  WARNING: Image not found: {img_path}")
            continue

        # Preprocess
        preprocessed = preprocess_image(str(img_path))

        # Save preprocessed image for inspection
        debug_path = img_path.parent / f"debug_preprocessed_{img_path.stem}.png"
        cv2.imwrite(str(debug_path), (preprocessed * 255).astype(np.uint8))
        print(f"  Saved preprocessed debug image: {debug_path}")

        # Inference
        pred_labels, confidences, pred_unicode = run_inference(
            MODEL_PATH, preprocessed, labels, label_to_char, vocab
        )

        # Transliterate
        transliterated = transliterate_jawa(pred_labels)

        print(f"\n  === RESULTS ===")
        print(f"  Predicted labels: {pred_labels}")
        print(f"  Confidences:      {[f'{c:.4f}' for c in confidences]}")
        print(f"  Unicode:          {pred_unicode}")
        print(f"  Transliterated:   {transliterated}")
        print(f"  Expected:         aku lagi turu")
        print(f"  Match:            {'YES ✓' if transliterated.replace(' ', '') == 'akulagituru' else 'NO ✗'}")
        print()

    print("=" * 70)
    print(" TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
