#!/usr/bin/env python3
import cv2
import numpy as np
from pathlib import Path

def otsu_threshold(img_gray):
    # Compute histogram
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).ravel()
    total = img_gray.size
    
    sum_all = sum(i * hist[i] for i in range(256))
    sum_b = 0.0
    w_b = 0
    max_var = 0.0
    best_thresh = 128
    
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
            
        sum_b += t * hist[t]
        mean_b = sum_b / w_b
        mean_f = (sum_all - sum_b) / w_f
        
        var_between = float(w_b) * float(w_f) * (mean_b - mean_f) ** 2
        if var_between > max_var:
            max_var = var_between
            best_thresh = t
            
    return best_thresh

def preprocess_dart_style(image_path):
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
        
    h, w = img_gray.shape
    
    # Edge sampling to check background
    strip_w = max(2, int(np.ceil(w * 0.05)))
    strip_h = max(2, int(np.ceil(h * 0.05)))
    
    edge_pixels = []
    for y in range(h):
        for x in range(w):
            if y < strip_h or y >= h - strip_h or x < strip_w or x >= w - strip_w:
                edge_pixels.append(img_gray[y, x])
    
    edge_avg = np.mean(edge_pixels) if edge_pixels else 128.0
    background_is_bright = edge_avg > 128
    
    otsu = otsu_threshold(img_gray)
    print(f"{image_path.name}: Edge Avg={edge_avg:.1f}, Otsu={otsu}, Bright Bg={background_is_bright}")
    
    # Normalize: white text on black background
    normalized = np.zeros_like(img_gray)
    for y in range(h):
        for x in range(w):
            v = int(img_gray[y, x])
            if background_is_bright:
                if v <= otsu:
                    normalized[y, x] = int(clip(255 - (v * 255 // (otsu + 1)), 0, 255))
                else:
                    normalized[y, x] = 0
            else:
                if v >= otsu:
                    normalized[y, x] = int(clip((v - otsu) * 255 // (255 - otsu + 1), 0, 255))
                else:
                    normalized[y, x] = 0
                    
    # Border clearing
    _, thresh = cv2.threshold(normalized, 25, 255, cv2.THRESH_BINARY)
    mask = np.zeros((h+2, w+2), np.uint8)
    for x in range(w):
        if thresh[0, x] == 255:
            cv2.floodFill(thresh, mask, (x, 0), 0)
        if thresh[h-1, x] == 255:
            cv2.floodFill(thresh, mask, (x, h-1), 0)
    for y in range(h):
        if thresh[y, 0] == 255:
            cv2.floodFill(thresh, mask, (0, y), 0)
        if thresh[y, w-1] == 255:
            cv2.floodFill(thresh, mask, (w-1, y), 0)
            
    normalized[thresh == 0] = 0
    
    # Morphological noise removal (minimum 2 active neighbors)
    cleaned = np.zeros_like(normalized)
    for y in range(h):
        for x in range(w):
            v = normalized[y, x]
            if v > 25:
                # Count neighbors
                neighbors = 0
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dx == 0 and dy == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if normalized[ny, nx] > 25:
                                neighbors += 1
                if neighbors >= 2:
                    cleaned[y, x] = v
                    
    # Contrast stretching
    max_val = np.max(cleaned)
    if max_val > 0 and max_val < 255:
        cleaned = (cleaned.astype(np.float32) * 255.0 / max_val).astype(np.uint8)
        
    # Crop to bounding box
    coords = np.column_stack(np.where(cleaned > 15))
    if coords.size > 0:
        min_y, min_x = coords.min(axis=0)
        max_y, max_x = coords.max(axis=0)
        padding = 4
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        max_x = min(w - 1, max_x + padding)
        max_y = min(h - 1, max_y + padding)
        cropped = cleaned[min_y:max_y+1, min_x:max_x+1]
    else:
        cropped = cleaned
        
    # Resize keeping aspect ratio
    crop_h, crop_w = cropped.shape
    scale = 26.0 / crop_h
    if crop_w * scale > 240:
        scale = 240.0 / crop_w
    new_w = int(round(crop_w * scale))
    new_h = int(round(crop_h * scale))
    
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    
    # Canvas
    canvas = np.zeros((32, 256), dtype=np.uint8)
    start_x = (256 - new_w) // 2
    start_y = (32 - new_h) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized
    return canvas

def clip(v, mn, mx):
    return min(mx, max(mn, v))

def preprocess_simple(image_path):
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    h, w = img_gray.shape
    avg = np.mean(img_gray)
    if avg > 127:
        inverted = 255 - img_gray
    else:
        inverted = img_gray.copy()
    _, thresh = cv2.threshold(inverted, 30, 255, cv2.THRESH_BINARY)
    mask = np.zeros((h+2, w+2), np.uint8)
    for x in range(w):
        if thresh[0, x] == 255:
            cv2.floodFill(thresh, mask, (x, 0), 0)
        if thresh[h-1, x] == 255:
            cv2.floodFill(thresh, mask, (x, h-1), 0)
    for y in range(h):
        if thresh[y, 0] == 255:
            cv2.floodFill(thresh, mask, (0, y), 0)
        if thresh[y, w-1] == 255:
            cv2.floodFill(thresh, mask, (w-1, y), 0)
    inverted[thresh == 0] = 0
    coords = np.column_stack(np.where(inverted > 15))
    if coords.size > 0:
        min_y, min_x = coords.min(axis=0)
        max_y, max_x = coords.max(axis=0)
        padding = 4
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        max_x = min(w - 1, max_x + padding)
        max_y = min(h - 1, max_y + padding)
        cropped = inverted[min_y:max_y+1, min_x:max_x+1]
    else:
        cropped = inverted
    crop_h, crop_w = cropped.shape
    scale = 26.0 / crop_h
    if crop_w * scale > 240:
        scale = 240.0 / crop_w
    new_w = int(round(crop_w * scale))
    new_h = int(round(crop_h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((32, 256), dtype=np.uint8)
    start_x = (256 - new_w) // 2
    start_y = (32 - new_h) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized
    return canvas

def main():
    testing_dir = Path("/home/admin/Developer/projects/AKSARA/testing")
    out_dir = Path("/home/admin/Developer/projects/AKSARA/preprocessed_debug")
    out_dir.mkdir(exist_ok=True)
    
    images = list(testing_dir.glob("*.png")) + list(testing_dir.glob("*.jpeg")) + list(testing_dir.glob("*.jpg"))
    for img_path in images:
        try:
            simple = preprocess_simple(img_path)
            dart = preprocess_dart_style(img_path)
            
            cv2.imwrite(str(out_dir / f"{img_path.stem}_simple.png"), simple)
            cv2.imwrite(str(out_dir / f"{img_path.stem}_dart.png"), dart)
            print(f"Saved debug images for {img_path.name}")
        except Exception as e:
            print(f"Error on {img_path.name}: {e}")

if __name__ == "__main__":
    main()
