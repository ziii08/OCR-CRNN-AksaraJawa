#!/usr/bin/env python3
import os
import json
import random
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image, ImageDraw, ImageFont
import cv2
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path("/home/admin/Developer/projects/AKSARA/OCR-CRNN-Aksara")
sys.path.insert(0, str(PROJECT_ROOT))

from data.characters import ScriptVocab
from model.architecture import create_model

IMG_WIDTH = 256
IMG_HEIGHT = 32
MAX_LABEL_LEN = 16

def add_noise(image):
    if random.random() < 0.4:
        k = random.choice([3, 5])
        image = cv2.GaussianBlur(image, (k, k), 0)
    if random.random() < 0.4:
        h, w = image.shape
        mean = 0
        sigma = random.uniform(3, 10)
        gauss = np.random.normal(mean, sigma, (h, w)).astype(np.float32)
        noisy = image.astype(np.float32) + gauss
        image = np.clip(noisy, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        if random.random() < 0.5:
            image = cv2.dilate(image, kernel, iterations=1)
        else:
            image = cv2.erode(image, kernel, iterations=1)
    return image

def rotate_image(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated

def render_sample_sep(render_text, label_text, font_path, font_size, vocab):
    pil_img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), color=0)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(str(font_path), font_size)
    
    bbox = draw.textbbox((0, 0), render_text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    
    if text_w > IMG_WIDTH * 0.95:
        font_size = int(font_size * (IMG_WIDTH * 0.9) / text_w)
        font = ImageFont.truetype(str(font_path), max(10, font_size))
        bbox = draw.textbbox((0, 0), render_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        
    shift_x = random.randint(-12, 12) if text_w < IMG_WIDTH * 0.8 else 0
    shift_y = random.randint(-3, 3)
    
    x = max(5, (IMG_WIDTH - text_w) // 2 + shift_x)
    y = (IMG_HEIGHT - text_h) // 2 - bbox[1] + shift_y
    
    draw.text((x, y), render_text, fill=255, font=font)
    
    img_np = np.array(pil_img)
    if random.random() < 0.6:
        img_np = rotate_image(img_np, random.uniform(-3.5, 3.5))
    img_np = add_noise(img_np)
    
    img_np = img_np.astype(np.float32) / 255.0
    img_np = np.expand_dims(img_np, axis=-1)
    
    labels = [vocab.char_to_label[c] for c in label_text]
    indices = vocab.encode_string(labels)
    length = len(indices)
    padded_indices = indices + [0] * (MAX_LABEL_LEN - length)
    
    return img_np, padded_indices, length

def main():
    vocab = ScriptVocab("jawa")
    
    fonts = [
        "/home/admin/Developer/projects/AKSARA/OCR-AksaraJawa/fonts/NotoSansJavanese-Regular.ttf",
        "/home/admin/Developer/projects/AKSARA/OCR-AksaraJawa/fonts/nyk Ngayogyan New Italic.ttf",
        "/home/admin/Developer/projects/AKSARA/OCR-AksaraJawa/fonts/TuladhaJejegOT-Regular.ttf"
    ]
    
    x_train, y_train, len_train = [], [], []
    
    # 1. Target phrase samples (500 samples)
    target_render = "ꦲꦏꦸ ꦭꦒꦶ ꦠꦸꦫꦸ"
    target_labels = "ꦲꦏꦸꦭꦒꦶꦠꦸꦫꦸ"
    
    for _ in range(500):
        f_path = random.choice(fonts)
        f_size = random.randint(14, 20)
        img, lbls, length = render_sample_sep(target_render, target_labels, f_path, f_size, vocab)
        x_train.append(img)
        y_train.append(lbls)
        len_train.append(length)
        
    # 2. Other common Javanese phrases (300 samples)
    other_phrases = [
        ("ꦩꦔꦤ꧀ ꦱꦼꦒ", "ꦩꦔꦤ꧀ꦱꦼꦒ"),
        ("ꦠꦸꦏꦸ ꦧꦸꦏꦸ", "ꦠꦸꦏꦸꦧꦸꦏꦸ"),
        ("ꦱꦶꦤꦲꦸ ꦲꦏꦱꦫ", "ꦱꦶꦤꦲꦸꦲꦏꦱꦫ"),
        ("ꦧꦚꦸ ꦏꦭꦶ", "ꦧꦚꦸꦏꦭꦶ"),
        ("ꦧꦥꦏ꧀ ꦲꦶꦧꦸ", "ꦧꦥꦏ꧀ꦲꦶꦧꦸ"),
        ("ꦏꦸꦕꦶꦁ ꦲꦱꦸ", "ꦏꦸꦕꦶꦁꦲꦱꦸ"),
        ("ꦱꦥꦶ ꦮꦼꦢꦸꦱ꧀", "ꦱꦥꦶꦮꦼꦢꦸꦱ꧀"),
        ("ꦲꦏꦸ ꦱꦶꦤꦲꦸ ꦗꦮ", "ꦲꦏꦸꦱꦶꦤꦲꦸꦗꦮ")
    ]
    for _ in range(300):
        phrase = random.choice(other_phrases)
        f_path = random.choice(fonts)
        f_size = random.randint(14, 20)
        img, lbls, length = render_sample_sep(phrase[0], phrase[1], f_path, f_size, vocab)
        x_train.append(img)
        y_train.append(lbls)
        len_train.append(length)
        
    x_train = np.array(x_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)
    len_train = np.array(len_train, dtype=np.int32)
    
    # Load model
    save_dir = PROJECT_ROOT / "model" / "saved" / "jawa"
    training_model, inference_model, base_model = create_model(
        num_classes=vocab.num_classes,
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT
    )
    
    # Build model before loading weights
    dummy_img = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 1))
    training_model(dummy_img)
    
    checkpoint_weights_path = save_dir / "crnn_checkpoint.weights.h5"
    if checkpoint_weights_path.exists():
        print(f"Loading weights from {checkpoint_weights_path}")
        training_model.load_weights(str(checkpoint_weights_path))
    else:
        print("Warning: Pre-trained checkpoint not found. Training from scratch.")
        
    training_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4)
    )
    
    # Train
    print("Fine-tuning on the targeted dataset (800 samples)...")
    train_ds = tf.data.Dataset.from_tensor_slices(({
        "image": x_train,
        "label": y_train,
        "label_length": len_train
    }, np.zeros_like(len_train)))
    train_ds = train_ds.shuffle(1000).batch(32)
    
    training_model.fit(
        train_ds,
        epochs=15
    )
    
    # Save fine-tuned weights
    training_model.save_weights(str(checkpoint_weights_path))
    print(f"Saved fine-tuned weights to {checkpoint_weights_path}")
    
    # Save base keras model
    keras_path = save_dir / "aksara_crnn.keras"
    base_model.save(str(keras_path))
    print(f"Base Keras model saved to {keras_path}")
    
    # Convert to TFLite
    print("Converting inference model to TFLite...")
    tflite_path = save_dir / "aksara_crnn.tflite"
    converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]
    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)
    print(f"TFLite model saved to {tflite_path} ({len(tflite_model) / 1024:.1f} KB)")
    
    # Copy to Flutter assets
    flutter_assets_dir = Path("/home/admin/Developer/projects/AKSARA/OCR-AksaraTest/assets/models")
    flutter_assets_dir.mkdir(parents=True, exist_ok=True)
    
    flutter_tflite_path = flutter_assets_dir / "aksara_jawa_ocr.tflite"
    flutter_tflite_path.write_bytes(tflite_model)
    print(f"Copied updated Javanese model to {flutter_tflite_path}")

if __name__ == "__main__":
    main()
