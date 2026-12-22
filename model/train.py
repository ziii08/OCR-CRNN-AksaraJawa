#!/usr/bin/env python3
"""
Training script for Aksara Jawa and Aksara Sunda CRNN + CTC sequence OCR model.

V2.4: native CTC loss, augmentation that changes every epoch, cosine schedule, averaged (EMA)
weights, and checkpoints chosen by character error rate (on scanned lines when there are any)
instead of the loss on synthetic lines, which picked worse models (V2.1-V2.3 Jawa: epoch 3).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.characters import ScriptVocab  # noqa: E402
from model.architecture import create_model  # noqa: E402

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
IMG_WIDTH = 512
IMG_HEIGHT = 64
MAX_LABEL_LEN = 96  # Maximum labels in one line image; CTC has 128 timesteps at 512px width.
TIME_STEPS = IMG_WIDTH // 4  # model output steps (stride 4)
AUGMENT = os.environ.get("ONLINE_AUGMENT", "1") == "1"
ARTIFACTS = ["latest_checkpoint.weights.h5", "crnn_checkpoint.weights.h5", "training_log.csv", "labels.json", "train_state.json",
             "aksara_crnn.keras", "aksara_crnn.tflite", "aksara_crnn_latest.tflite"]


def edit_distance(a: list[int], b: list[int]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def greedy(logits: np.ndarray, blank: int) -> list[int]:
    ids = logits.argmax(axis=-1)
    return [int(k) for i, k in enumerate(ids) if k != blank and (i == 0 or k != ids[i - 1])]


class CerCallback(keras.callbacks.Callback):
    """Character error rate after every epoch, for rendered and for scanned lines apart.
    Puts val_cer / scan_cer / select_cer into the logs, for the checkpoint and the csv."""

    def __init__(self, val_ds, samples: list[dict], vocab):
        super().__init__()
        self.val_ds, self.vocab = val_ds, vocab
        self.scan = np.array([s.get("profile") == "real" for s in samples])
        self.truth = [vocab.encode_string(s["labels"]) for s in samples]

    def on_epoch_end(self, epoch, logs=None):
        reads = []
        for inputs, _ in self.val_ds:
            reads += [greedy(x, self.vocab.num_classes) for x in self.model.base_model(inputs["image"], training=False).numpy()]
        errors = np.array([edit_distance(t, r) for t, r in zip(self.truth, reads)])
        length = np.array([len(t) for t in self.truth])
        out = {"val_cer": errors[~self.scan].sum() / max(1, length[~self.scan].sum())}
        if self.scan.any():
            out["scan_cer"] = errors[self.scan].sum() / length[self.scan].sum()
        out["select_cer"] = out.get("scan_cer", out["val_cer"])
        if logs is not None:
            logs.update({k: float(v) for k, v in out.items()})
        print(f"\n[epoch {epoch + 1}] " + " ".join(f"{k}={v:.4f}" for k, v in out.items()))
        for i in np.random.default_rng(epoch).choice(len(reads), 3, replace=False):
            print("  expected :", self.vocab.decode_to_unicode(self.truth[i]))
            print("  read     :", self.vocab.decode_to_unicode(reads[i]), flush=True)


class ArtifactExportCallback(keras.callbacks.Callback):
    def __init__(self, save_dir: Path, export_dir: Path | None):
        super().__init__()
        self.save_dir, self.export_dir = save_dir, export_dir

    def on_epoch_end(self, epoch, logs=None):
        copy_artifacts(self.save_dir, self.export_dir)


class LrPlan(keras.callbacks.Callback):
    """Warm-up, then cosine to 1% of the peak. With a time budget the number of epochs is fixed
    after the first one, from its real duration, so the schedule always reaches its end.
    A resumed run continues the schedule where it stopped (state from train_state.json)."""

    def __init__(self, peak: float, steps: int, epochs: int, hours: float, warmup: int = 1000,
                 state: dict | None = None):
        super().__init__()
        self.peak, self.steps, self.epochs, self.hours = peak, steps, epochs, hours
        self.warmup, self.step, self.started = max(1, min(warmup, steps)), 0, time.time()
        self.resumed = bool(state)
        if state:
            self.step, self.epochs = int(state["step"]), int(state["epochs_planned"])

    def on_train_batch_begin(self, batch, logs=None):
        if self.step % 20 == 0:
            t = min(1.0, max(0.0, (self.step - self.warmup) / max(1, self.steps * self.epochs - self.warmup)))
            up = min(1.0, (self.step + 1) / self.warmup)
            self.model.optimizer.learning_rate.assign(self.peak * up * (0.01 + 0.99 * 0.5 * (1 + float(np.cos(np.pi * t)))))
        self.step += 1

    def on_epoch_begin(self, epoch, logs=None):
        self.first_epoch = getattr(self, "first_epoch", epoch)

    def on_epoch_end(self, epoch, logs=None):
        used = time.time() - self.started
        if epoch == self.first_epoch and self.hours > 0 and not self.resumed:
            fit_in = 1 + int((self.hours * 3600 - used - 240) / used)  # 240 s for the export
            self.epochs = max(1, min(self.epochs, fit_in))
        if epoch == self.first_epoch:
            print(f"first epoch {used:.0f}s, planning {self.epochs} epochs", flush=True)
        if epoch + 1 >= self.epochs:
            self.model.stop_training = True


class StateSaver(keras.callbacks.Callback):
    """train_state.json after every epoch: what --resume needs besides the weights (the weights
    file alone restarted warm-up and cosine and forgot the best CER, Codex review B10)."""

    def __init__(self, path: Path, plan: LrPlan, best: float | None):
        super().__init__()
        self.path, self.plan, self.best = path, plan, best

    def on_epoch_end(self, epoch, logs=None):
        cer = (logs or {}).get("select_cer")
        if cer is not None and (self.best is None or cer < self.best):
            self.best = float(cer)
        self.path.write_text(json.dumps({"epoch": epoch + 1, "step": self.plan.step, "epochs_planned": self.plan.epochs,
                                         "best_select_cer": self.best, "peak_lr": self.plan.peak}, indent=1))


def fits_ctc(samples: list[dict], vocab: ScriptVocab) -> list[dict]:
    """CTC needs a step per label plus a blank between equal neighbours. A longer label cannot be
    read at all and makes the loss infinite; drop it (counted) instead of failing the run."""
    keep = []
    for s in samples:
        ids = vocab.encode_string(s["labels"])
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        if need <= TIME_STEPS and len(ids) <= MAX_LABEL_LEN:
            keep.append(s)
    if len(keep) < len(samples):
        print(f"  dropped {len(samples) - len(keep)} lines too long for {TIME_STEPS} CTC steps", flush=True)
    return keep


def copy_artifacts(save_dir: Path, export_dir: Path | None) -> None:
    if export_dir is None:
        return
    export_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        if (save_dir / name).exists():
            shutil.copy2(save_dir / name, export_dir / name)


def load_dataset_metadata(script_dir: Path) -> tuple[list[dict], list[dict]]:
    meta = json.loads((script_dir / "metadata.json").read_text(encoding="utf-8"))
    return meta["train"], meta["val"]


def augment(image: tf.Tensor) -> tf.Tensor:
    """Fresh every epoch: size, position, ink level, small missing patches, specks."""
    h = tf.cast(tf.random.uniform([], 0.86, 1.0) * IMG_HEIGHT, tf.int32)
    w = tf.cast(tf.random.uniform([], 0.86, 1.0) * IMG_WIDTH, tf.int32)
    small = tf.image.resize(image, [h, w])
    top = tf.random.uniform([], 0, IMG_HEIGHT - h + 1, tf.int32)
    left = tf.random.uniform([], 0, IMG_WIDTH - w + 1, tf.int32)
    moved = tf.image.pad_to_bounding_box(small, top, left, IMG_HEIGHT, IMG_WIDTH)
    image = tf.where(tf.random.uniform([]) < 0.6, moved, image)
    image = image * tf.random.uniform([], 0.75, 1.0)
    # specks and pinholes at 1/2 resolution
    r = tf.random.uniform([IMG_HEIGHT // 2, IMG_WIDTH // 2, 1])
    amount = tf.random.uniform([], 0.0, 0.004) * tf.cast(tf.random.uniform([]) < 0.4, tf.float32)
    r = tf.repeat(tf.repeat(r, 2, axis=0), 2, axis=1)
    image = tf.where(r < amount, 1.0, tf.where(r > 1.0 - amount, 0.0, image))
    # up to three erased 5x5..9x9 patches (broken strokes)
    for _ in range(3):
        s = tf.random.uniform([], 5, 10, tf.int32)
        y, x = tf.random.uniform([], 0, IMG_HEIGHT - 10, tf.int32), tf.random.uniform([], 0, IMG_WIDTH - 10, tf.int32)
        hole = tf.pad(tf.ones([s, s, 1]), [[y, IMG_HEIGHT - y - s], [x, IMG_WIDTH - x - s], [0, 0]])
        image = tf.where(tf.random.uniform([]) < 0.3, image * (1.0 - hole), image)
    return tf.ensure_shape(image, [IMG_HEIGHT, IMG_WIDTH, 1])


def make_dataset(samples: list[dict], script_dir: Path, vocab: ScriptVocab, training: bool) -> tf.data.Dataset:
    labels = np.zeros((len(samples), MAX_LABEL_LEN), np.int32)
    lengths = np.zeros(len(samples), np.int32)
    for i, s in enumerate(samples):
        ids = vocab.encode_string(s["labels"])
        if len(ids) > MAX_LABEL_LEN:
            raise ValueError(f"Label length {len(ids)} exceeds MAX_LABEL_LEN={MAX_LABEL_LEN}: {s.get('filename')}")
        labels[i, : len(ids)], lengths[i] = ids, len(ids)

    def load(path, label, length):
        image = tf.io.decode_png(tf.io.read_file(path), channels=1)
        return tf.ensure_shape(image, [IMG_HEIGHT, IMG_WIDTH, 1]), label, length

    def to_inputs(image, label, length):
        image = tf.cast(image, tf.float32) / 255.0
        if training and AUGMENT:
            image = augment(image)
        return {"image": image, "label": label, "label_length": length}, tf.zeros_like(length)

    ds = tf.data.Dataset.from_tensor_slices(([str(script_dir / s["filename"]) for s in samples], labels, lengths))
    # uint8 in memory: 32 KB per line (the old float32 disk cache took 131 KB)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(8192, reshuffle_each_iteration=True)
    ds = ds.map(to_inputs, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE, drop_remainder=training).prefetch(tf.data.AUTOTUNE)


def load_weights_tolerant(model, path: Path) -> None:
    """Load weights; if the vocab size changed (e.g. Sunda gained space/punctuation
    classes) keep every matching layer and re-initialise only the mismatched ones,
    so an old checkpoint can still warm-start the CNN/BiLSTM."""
    try:
        model.load_weights(str(path))
    except ValueError as exc:
        print(f"  Full load failed ({exc}).")
        print("  Loading matching layers only; mismatched layers (output) stay freshly initialised.")
        model.load_weights(str(path), skip_mismatch=True)


def export_tflite(script: str, weights: Path, out: Path) -> None:
    """Convert on the CPU in a new process: LSTMs built with a GPU present become CuDNN ops,
    which TFLite cannot convert."""
    code = f"""
import os, sys
sys.path.insert(0, {str(PROJECT_ROOT)!r})
import tensorflow as tf
from data.characters import ScriptVocab
from model.architecture import create_model
model, inference, _ = create_model(ScriptVocab({script!r}).num_classes, {IMG_WIDTH}, {IMG_HEIGHT})
model(tf.zeros((1, {IMG_HEIGHT}, {IMG_WIDTH}, 1)))
model.load_weights({str(weights)!r})
conv = tf.lite.TFLiteConverter.from_keras_model(inference)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
QUANTIZE
open({str(out)!r}, 'wb').write(conv.convert())
"""
    code = code.replace("QUANTIZE", "conv.optimizations = [tf.lite.Optimize.DEFAULT]" if script == "jawa" else "")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    print(f"TFLite: {out} ({out.stat().st_size / 1024:.0f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sequence CRNN model")
    parser.add_argument("--script", type=str, required=True, choices=["jawa", "sunda"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--resume", action="store_true", help="Start from the saved checkpoint if there is one")
    parser.add_argument("--initial-weights", type=str, default="", help="Checkpoint of a previous run to start from")
    parser.add_argument("--export-dir", type=str, default="", help="Directory to copy checkpoints/logs after each epoch")
    parser.add_argument("--time-limit-hours", type=float, default=float(os.environ.get("TIME_LIMIT_HOURS", 0)))
    parser.add_argument("--warmup-steps", type=int, default=int(os.environ.get("WARMUP_STEPS", 1000)),
                        help="LR warm-up; a fine-tune from a trained checkpoint needs few (e.g. 200)")
    args = parser.parse_args()

    script_dir = PROJECT_ROOT / "data" / "dataset" / args.script
    save_dir = PROJECT_ROOT / "model" / "saved" / args.script
    export_dir = Path(args.export_dir) if args.export_dir else None
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "crnn_checkpoint.weights.h5"
    latest_path = save_dir / "latest_checkpoint.weights.h5"

    vocab = ScriptVocab(args.script)
    train_samples, val_samples = load_dataset_metadata(script_dir)
    train_samples, val_samples = fits_ctc(train_samples, vocab), fits_ctc(val_samples, vocab)
    train_ds = make_dataset(train_samples, script_dir, vocab, training=True)
    val_ds = make_dataset(val_samples, script_dir, vocab, training=False)
    steps = len(train_samples) // BATCH_SIZE
    print(f"train {len(train_samples)} lines ({steps} steps of {BATCH_SIZE}), val {len(val_samples)}", flush=True)

    training_model, _, base_model = create_model(vocab.num_classes, IMG_WIDTH, IMG_HEIGHT)
    # no XLA: the native CTC op does not support it
    training_model.compile(optimizer=keras.optimizers.Adam(args.lr, clipnorm=5.0, use_ema=True, ema_momentum=0.999),
                           jit_compile=False)
    training_model(tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 1), dtype=tf.float32))

    # resume = continue an interrupted run of this save dir (weights + schedule + best CER);
    # initial weights = start a new schedule from another run's checkpoint (warm start)
    state_path = save_dir / "train_state.json"
    state = json.loads(state_path.read_text()) if args.resume and state_path.exists() and latest_path.exists() else None
    if state:
        print(f"Resuming after epoch {state['epoch']} (step {state['step']}, best select_cer {state['best_select_cer']})")
        training_model.load_weights(str(latest_path))
    elif args.initial_weights:
        start = Path(args.initial_weights)
        if not start.exists():
            raise SystemExit(f"--initial-weights not found: {start}")
        print(f"Warm start from {start} ...")
        load_weights_tolerant(training_model, start)
    elif args.resume and latest_path.exists():
        print(f"Resuming from {latest_path} without train_state.json: schedule starts again")
        training_model.load_weights(str(latest_path))
    initial_epoch = state["epoch"] if state else 0
    best = state.get("best_select_cer") if state else None
    plan = LrPlan(args.lr, steps, args.epochs, args.time_limit_hours, args.warmup_steps, state)
    if initial_epoch >= plan.epochs:
        print("Nothing left to train: the planned epochs are done.")

    callbacks = [
        keras.callbacks.SwapEMAWeights(swap_on_epoch=True),  # everything below sees averaged weights
        CerCallback(val_ds, val_samples, vocab),
        keras.callbacks.ModelCheckpoint(str(best_path), monitor="select_cer", mode="min", save_best_only=True,
                                        save_weights_only=True, verbose=1, initial_value_threshold=best),
        keras.callbacks.ModelCheckpoint(str(latest_path), save_weights_only=True),
        keras.callbacks.CSVLogger(str(save_dir / "training_log.csv"), append=bool(state)),
        plan,
        StateSaver(state_path, plan, best),
        ArtifactExportCallback(save_dir, export_dir),
    ]
    if initial_epoch < plan.epochs:
        training_model.fit(train_ds, epochs=max(args.epochs, plan.epochs), initial_epoch=initial_epoch,
                           callbacks=callbacks, verbose=2)

    labels = {"class_names": vocab.labels, "label_to_char": vocab.label_to_char, "index_to_label": vocab.idx_to_label}
    (save_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    export_tflite(args.script, best_path, save_dir / "aksara_crnn.tflite")
    export_tflite(args.script, latest_path, save_dir / "aksara_crnn_latest.tflite")
    training_model.load_weights(str(best_path))
    base_model.save(str(save_dir / "aksara_crnn.keras"))
    copy_artifacts(save_dir, export_dir)


if __name__ == "__main__":
    main()
