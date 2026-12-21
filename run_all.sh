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
SCRIPT="jawa"
DATASET_DIR="$PROJECT_DIR/data/dataset/$SCRIPT"
SAVE_DIR="$PROJECT_DIR/model/saved/$SCRIPT"
KAGGLE_OUTPUT_DIR="/kaggle/working/aksara_jawa_ocr_outputs"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-100000}"
VAL_SAMPLES="${VAL_SAMPLES:-5000}"
EPOCHS="${EPOCHS:-45}"
LR="${LR:-5e-4}"
RESUME="${RESUME:-1}"
CLEAN_DATASET="${CLEAN_DATASET:-0}"
FORCE_REGENERATE="${FORCE_REGENERATE:-0}"
INITIAL_WEIGHTS="${INITIAL_WEIGHTS:-}"
NATURAL_RATIO="${NATURAL_RATIO:-0.7}"
# V2.1 data knobs, read by data/generate_sequence.py from the environment.
export LIGHT_BG_RATIO="${LIGHT_BG_RATIO:-0.0}"            # inference is always white-on-black
export CONTINUOUS_RATIO="${CONTINUOUS_RATIO:-0.75}"        # Jawa: share of no-space (printed) lines
export INFERENCE_LIKE_RATIO="${INFERENCE_LIKE_RATIO:-0.35}" # share passed through app-style preprocess
export GLYPH_VARIATION_RATIO="${GLYPH_VARIATION_RATIO:-0.35}" # stroke weight / slant variation (V2.2)
export CLUTTER_RATIO="${CLUTTER_RATIO:-0.15}"                 # neighbour-line fragments / side bars (V2.2)
export SPELLING_VARIATION_RATIO="${SPELLING_VARIATION_RATIO:-1.0}" # letters missing from NusaX: pepet, dda, murda / é (V2.3)
export REALISTIC_RATIO="${REALISTIC_RATIO:-0.8}"     # rendered on a page and cleaned like inference (V2.4)
export WIKISOURCE_RATIO="${WIKISOURCE_RATIO:-0.8}"   # share of corpus lines from Wikisource (V2.4)
export OLD_PRINT_RATIO="${OLD_PRINT_RATIO:-0.35}"    # halftone paper / slanted old type (V2.4)
export REAL_REPEAT="${REAL_REPEAT:-2}"               # copies of each scanned line, if data/real_lines exists (V2.4)

echo "=========================================================================="
echo " Starting Javanese Sequence OCR CRNN + CTC Training Pipeline "
echo "  Project Dir: $PROJECT_DIR"
echo "  Python Exec: $PYTHON"
echo "  Train Samples: $TRAIN_SAMPLES"
echo "  Val Samples: $VAL_SAMPLES"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LR"
echo "  Resume: $RESUME"
echo "  Natural Corpus Ratio: $NATURAL_RATIO"
echo "  Light Background Ratio: $LIGHT_BG_RATIO"
echo "  Continuous (no-space) Ratio: $CONTINUOUS_RATIO"
echo "  Inference-like Ratio: $INFERENCE_LIKE_RATIO"
echo "  Glyph Variation Ratio: $GLYPH_VARIATION_RATIO"
echo "  Clutter Ratio: $CLUTTER_RATIO"
echo "  Spelling Variation Ratio: $SPELLING_VARIATION_RATIO"
echo "  Realistic / Wikisource / Old print: $REALISTIC_RATIO / $WIKISOURCE_RATIO / $OLD_PRINT_RATIO, real x$REAL_REPEAT"
echo "=========================================================================="

# 1. Optionally clean old dataset
if [ "$CLEAN_DATASET" = "1" ]; then
    echo "Cleaning old Javanese dataset..."
    rm -rf "$DATASET_DIR"
fi

# 2. Generate Javanese dataset (100,000 training, 5,000 validation samples)
if [ "$FORCE_REGENERATE" = "1" ] || [ ! -f "$DATASET_DIR/metadata.json" ]; then
    echo -e "\n[Step 1/3] Generating Javanese sentence images..."
    $PYTHON "$PROJECT_DIR/data/generate_sequence.py" \
        --script "$SCRIPT" \
        --train-samples "$TRAIN_SAMPLES" \
        --val-samples "$VAL_SAMPLES" \
        --natural-ratio "$NATURAL_RATIO"
else
    echo -e "\n[Step 1/3] Reusing existing Javanese dataset at $DATASET_DIR"
    echo "Set FORCE_REGENERATE=1 to rebuild it."
fi

# 3. Train Javanese model
echo -e "\n[Step 2/3] Training Javanese CRNN + CTC model..."
TRAIN_ARGS=("--script" "$SCRIPT" "--epochs" "$EPOCHS" "--lr" "$LR")
if [ "$RESUME" = "1" ]; then
    TRAIN_ARGS+=("--resume")
fi
if [ -n "$INITIAL_WEIGHTS" ]; then
    TRAIN_ARGS+=("--initial-weights" "$INITIAL_WEIGHTS")
fi
if [ -d "/kaggle/working" ]; then
    mkdir -p "$KAGGLE_OUTPUT_DIR"
    TRAIN_ARGS+=("--export-dir" "$KAGGLE_OUTPUT_DIR")
fi
$PYTHON "$PROJECT_DIR/model/train.py" "${TRAIN_ARGS[@]}"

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

if [ -d "/kaggle/working" ]; then
    echo -e "\nCopying Javanese training outputs to $KAGGLE_OUTPUT_DIR ..."
    mkdir -p "$KAGGLE_OUTPUT_DIR"
    cp "$SAVE_DIR/aksara_crnn.tflite" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    cp "$SAVE_DIR/aksara_crnn.keras" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    cp "$SAVE_DIR/labels.json" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    cp "$SAVE_DIR/crnn_checkpoint.weights.h5" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    cp "$SAVE_DIR/latest_checkpoint.weights.h5" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    cp "$SAVE_DIR/training_log.csv" "$KAGGLE_OUTPUT_DIR/" 2>/dev/null || true
    rm -rf "$DATASET_DIR"  # can be regenerated; keeps the notebook output small
fi

echo -e "\n=========================================================================="
echo " Javanese training completed successfully!"
echo "=========================================================================="
