#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$PROJECT_DIR/venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/venv/bin/python"
elif [ -f "$PROJECT_DIR/../ocr-venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/../ocr-venv/bin/python"
elif [ -f "$PROJECT_DIR/ocr-venv/bin/python" ]; then
    PYTHON="$PROJECT_DIR/ocr-venv/bin/python"
elif [ -n "$VIRTUAL_ENV" ]; then
    PYTHON="python"
else
    PYTHON="python3"
fi

FLUTTER_ASSETS_DIR="$PROJECT_DIR/../OCR-AksaraTest/assets/models"

echo "=========================================================================="
echo " Starting Javanese Sequence OCR CRNN + CTC Training Pipeline "
echo "  Project Dir: $PROJECT_DIR"
echo "  Python Exec: $PYTHON"
echo "=========================================================================="

# 1. Clean old dataset
echo "Cleaning old Javanese dataset..."
rm -rf "$PROJECT_DIR/data/dataset/jawa"

# 2. Generate Javanese dataset (100,000 training, 5,000 validation samples)
echo -e "\n[Step 1/3] Generating Javanese sentence images..."
$PYTHON "$PROJECT_DIR/data/generate_sequence.py" --script jawa --train-samples 100000 --val-samples 5000

# 3. Train Javanese model
echo -e "\n[Step 2/3] Training Javanese CRNN + CTC model..."
$PYTHON "$PROJECT_DIR/model/train.py" --script jawa --epochs 45 --lr 5e-4

# 4. Deploy Javanese model to Flutter assets
if [ -d "$PROJECT_DIR/../OCR-AksaraTest" ]; then
    echo -e "\n[Step 3/3] Deploying Javanese model to Flutter assets..."
    mkdir -p "$FLUTTER_ASSETS_DIR"
    cp "$PROJECT_DIR/model/saved/jawa/aksara_crnn.tflite" "$FLUTTER_ASSETS_DIR/aksara_jawa_ocr.tflite"
    cp "$PROJECT_DIR/model/saved/jawa/labels.json" "$FLUTTER_ASSETS_DIR/labels_jawa.json"
    echo "Copied models to Flutter assets."
else
    echo -e "\n[Step 3/3] Flutter project directory not found. Skipping local deployment."
    echo "TFLite model and labels are available at:"
    echo "  $PROJECT_DIR/model/saved/jawa/aksara_crnn.tflite"
    echo "  $PROJECT_DIR/model/saved/jawa/labels.json"
fi

echo -e "\n=========================================================================="
echo " Javanese training completed successfully!"
echo "=========================================================================="

