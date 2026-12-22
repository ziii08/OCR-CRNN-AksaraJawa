#!/usr/bin/env python3
"""
Generate synthetic sequence (line-level) dataset for Javanese and Sundanese CRNN OCR models.
Renders mixed short words and full line text into 512x64 images.

Enhanced augmentation for robustness:
- Text intensity variation (200-255)
- Background noise (0-30)
- More aggressive blur and gaussian noise
- Elastic distortion
- Random contrast reduction
- Wider font size range (16-40)
- Random scale jitter
- Synthetic weight variation (dilate/erode)
- Random kerning (character-by-character rendering)
- Perspective transform
- Hard negative mining for ha/ya/la confusion
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import sys
import tarfile
import time
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features
from fontTools.ttLib import TTFont
from scipy.ndimage import map_coordinates, gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data import realistic  # noqa: E402
from data.characters import ScriptVocab  # noqa: E402

FONTS_DIR = PROJECT_ROOT / "data" / "fonts"
all_fonts = sorted([
    p for p in FONTS_DIR.glob("*")
    if p.suffix.lower() in {".ttf", ".otf"}
])

EXCLUDED_JAWA_FONT_NAMES = {
    # These fonts render Javanese Unicode as tofu boxes/fallback glyphs or miss
    # required characters such as ꦎ, which pollutes synthetic OCR labels.
    "Adipati_Genk.ttf",
    "Demak-draft.ttf",
    "GEKA.ttf",
    "Genk-Kobra_Elysanti_rev.ttf",
    "Genk-Kobra_Java_rev.ttf",
    "Genk-Kobra_Jawa_rev.ttf",
    "Genk-Kobra_JeJe_Rev.ttf",
    "Genk-Kobra_ndomblong_Rev.ttf",
    "Hanacaraka_Normal.ttf",
    "Java_Genk-Kobra_Rev.ttf",
    "gerbangpraja.ttf",
    "javabugida_0001.otf",
}

JAWA_FONT_UNSUPPORTED_LABELS = {
    # CARAKAN_JAWA renders the rest of the script clearly, but ꦎ falls back.
    "CARAKAN_JAWA.otf": {"swara_o"},
}


def is_valid_jawa_font(path: Path) -> bool:
    return "sunda" not in path.name.lower() and path.name not in EXCLUDED_JAWA_FONT_NAMES


def compatible_font_paths(script: str, font_paths: list[Path], labels: list[str]) -> list[Path]:
    if script != "jawa":
        return font_paths

    label_set = set(labels)
    compatible = [
        path for path in font_paths
        if not (JAWA_FONT_UNSUPPORTED_LABELS.get(path.name, set()) & label_set)
    ]
    return compatible or font_paths


FONTS_MAP = {
    "jawa": [p for p in all_fonts if is_valid_jawa_font(p)],
    "sunda": [p for p in all_fonts if "sunda" in p.name.lower() or "sundanese" in p.name.lower()]
}

CANVAS_W = 512
CANVAS_H = 64
MAX_LABEL_LEN = 96
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus_v2"
REAL_LINES_DIR = PROJECT_ROOT / "data" / "real_lines"

def load_natural_corpus(split: str) -> list[dict]:
    path = CORPUS_DIR / f"{split}.jsonl"
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records

def _skeleton_grams(texts, n: int = 10) -> set[str]:
    grams = set()
    for t in texts:
        s = "".join(c for c in t if 0xA984 <= ord(c) <= 0xA9B2 or 0x1B83 <= ord(c) <= 0x1BA0)
        grams.update(s[i:i + n] for i in range(len(s) - n + 1))
    return grams


def load_wikisource(split: str) -> list[dict]:
    """Real running text from Wikisource (see corpus_v2/wikisource_attribution.json).

    Val = every chunk of ~8% of the source works (split by work, not by chunk: neighbouring
    chunks of one book on both sides made val text predictable). Training text also leaves out
    chunks sharing a 10-letter consonant run with the scanned val lines, which are the same
    books (901 such chunks were in V2.4 training, Codex review B6)."""
    path = CORPUS_DIR / "wikisource.jsonl.gz"
    if not path.exists():
        return []
    held_out = set()
    val_scans = REAL_LINES_DIR / "val.jsonl"
    if split == "train" and val_scans.exists():
        held_out = _skeleton_grams(json.loads(l)["text"] for l in val_scans.open(encoding="utf-8") if l.strip())
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            in_val = zlib.crc32(row.get("source", row["text"]).encode()) % 100 < 8
            if in_val != (split == "val"):
                continue
            if held_out and _skeleton_grams([row["text"]]) & held_out:
                continue
            records.append({"wikisource": True, "unicode": row["text"], "labels": [], "source": "wikisource"})
    return records


@lru_cache(maxsize=None)
def _font_hash(path_str: str) -> str:
    return hashlib.sha1(Path(path_str).read_bytes()).hexdigest()


def font_split(font_paths: list[Path], split: str) -> list[Path]:
    """Hold out the last 20% of font files (by name) as unseen, as in V2.1-V2.4, so a model
    warm-started from those runs still has never seen the held-out fonts. Byte-identical copies
    count once: nyk_Ngayogyan_New_Italic.ttf (held out) is the same file as the trained
    "nyk Ngayogyan New Italic.ttf", so it is dropped from the unseen set (it inflated unseen
    exact match 39.8 -> 48.0%, Codex review B6), and a duplicate is not trained twice as often."""
    paths = sorted(font_paths, key=lambda path: path.name.lower())
    holdout_count = max(1, round(len(paths) * 0.2))
    train, val = paths[:-holdout_count] or paths, paths[-holdout_count:]
    seen: set[str] = set()
    unique_train = []
    for path in train:
        h = _font_hash(str(path))
        if h not in seen:
            seen.add(h)
            unique_train.append(path)
    if split != "val":
        return unique_train
    unique_val = []
    for path in val:
        h = _font_hash(str(path))
        if h not in seen:
            seen.add(h)
            unique_val.append(path)
    return unique_val


@lru_cache(maxsize=65536)
def fits_canvas(path_str: str, text: str) -> bool:
    """Does `text` fit the fixed 512x64 canvas of the plain render path at its smallest size
    (14 px, 90% of the width)?"""
    font = ImageFont.truetype(path_str, 14)
    left, top, right, bottom = font.getbbox(text)
    return right - left <= CANVAS_W * 0.9 and bottom - top <= CANVAS_H - 2


def has_visible_text(image: np.ndarray) -> bool:
    background = float(np.median(image))
    visible_pixels = np.count_nonzero(
        np.abs(image.astype(np.float32) - background) > 20.0
    )
    return image.std() >= 4.0 and visible_pixels >= 24


def elastic_distortion(image: np.ndarray, alpha: float = 8.0, sigma: float = 3.0) -> np.ndarray:
    """Apply elastic distortion to simulate different rendering/writing styles."""
    h, w = image.shape
    # Generate random displacement fields
    dx = gaussian_filter(np.random.randn(h, w) * alpha, sigma)
    dy = gaussian_filter(np.random.randn(h, w) * alpha, sigma)

    # Create coordinate grids
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    indices = [
        np.clip(y_coords + dy, 0, h - 1).reshape(-1),
        np.clip(x_coords + dx, 0, w - 1).reshape(-1)
    ]

    distorted = map_coordinates(image.astype(np.float64), indices, order=1, mode='constant', cval=0.0)
    return np.clip(distorted.reshape(h, w), 0, 255).astype(np.uint8)


def random_scale_jitter(image: np.ndarray, scale_range: tuple = (0.85, 1.15)) -> np.ndarray:
    """Randomly rescale text within the canvas to simulate size variation."""
    h, w = image.shape
    scale = random.uniform(*scale_range)

    new_h = int(h * scale)
    new_w = int(w * scale)
    if new_h < 8 or new_w < 32:
        return image

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create output canvas of original size
    out = np.zeros((h, w), dtype=np.uint8)

    # Center the resized image onto the output canvas
    y_off = max(0, (h - new_h) // 2)
    x_off = max(0, (w - new_w) // 2)

    # Crop if resized is larger than original
    src_y = max(0, (new_h - h) // 2)
    src_x = max(0, (new_w - w) // 2)

    copy_h = min(new_h - src_y, h - y_off)
    copy_w = min(new_w - src_x, w - x_off)

    out[y_off:y_off + copy_h, x_off:x_off + copy_w] = resized[src_y:src_y + copy_h, src_x:src_x + copy_w]
    return out


def perspective_transform(image: np.ndarray, max_warp: float = 0.02) -> np.ndarray:
    """Apply a light random perspective transform to simulate camera angle variation."""
    h, w = image.shape
    # Define source corners
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # Add random perturbation to destination corners
    warp_x = w * max_warp
    warp_y = h * max_warp
    dst = np.float32([
        [random.uniform(0, warp_x), random.uniform(0, warp_y)],
        [w - random.uniform(0, warp_x), random.uniform(0, warp_y)],
        [w - random.uniform(0, warp_x), h - random.uniform(0, warp_y)],
        [random.uniform(0, warp_x), h - random.uniform(0, warp_y)]
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped


def add_noise(image: np.ndarray) -> np.ndarray:
    """Add random noise augmentation to the image (enhanced version)."""
    # --- Synthetic weight variation (dilate/erode, 30% probability) ---
    if random.random() < 0.30:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        if random.random() < 0.5:
            image = cv2.dilate(image, kernel, iterations=1)
        else:
            image = cv2.erode(image, kernel, iterations=1)

    # --- Random blur (increased probability and kernel variety) ---
    if random.random() < 0.45:
        k = random.choice([3, 5, 7])
        sigma = random.uniform(0.5, 2.0)
        image = cv2.GaussianBlur(image, (k, k), sigma)

    # --- Random Gaussian noise (increased probability and range) ---
    if random.random() < 0.45:
        h, w = image.shape
        sigma = random.uniform(5, 25)
        gauss = np.random.normal(0, sigma, (h, w)).astype(np.float32)
        noisy = image.astype(np.float32) + gauss
        image = np.clip(noisy, 0, 255).astype(np.uint8)

    # --- Random thinning/thickening (erosion/dilation) ---
    if random.random() < 0.35:
        kernel_size = random.choice([(2, 2), (3, 3)])
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        if random.random() < 0.5:
            image = cv2.dilate(image, kernel, iterations=1)
        else:
            image = cv2.erode(image, kernel, iterations=1)

    # --- Elastic distortion ---
    if random.random() < 0.3:
        alpha = random.uniform(4.0, 12.0)
        sigma = random.uniform(2.0, 4.0)
        image = elastic_distortion(image, alpha=alpha, sigma=sigma)

    # --- Random brightness/contrast shift ---
    if random.random() < 0.4:
        # Contrast factor (0.7 = lower contrast, 1.3 = higher contrast)
        contrast = random.uniform(0.6, 1.4)
        # Brightness shift
        brightness = random.uniform(-15, 15)
        img_f = image.astype(np.float32)
        img_f = img_f * contrast + brightness
        image = np.clip(img_f, 0, 255).astype(np.uint8)

    # --- Random contrast reduction (teach model to handle low-contrast) ---
    if random.random() < 0.2:
        # Reduce the dynamic range: map [0,255] -> [low, high]
        low = random.randint(0, 30)
        high = random.randint(180, 255)
        img_f = image.astype(np.float32) / 255.0
        img_f = img_f * (high - low) + low
        image = np.clip(img_f, 0, 255).astype(np.uint8)

    # --- Random scale jitter ---
    if random.random() < 0.25:
        image = random_scale_jitter(image, scale_range=(0.88, 1.12))

    # --- Simulated low-resolution downsampling & upsampling (30% probability) ---
    if random.random() < 0.30:
        h, w = image.shape
        # Downscale by a random factor between 1.5x and 3.0x
        scale = random.uniform(1.5, 3.0)
        new_h = max(8, int(h / scale))
        new_w = max(32, int(w / scale))
        # Downscale
        downscaled = cv2.resize(image, (new_w, new_h), interpolation=random.choice([cv2.INTER_AREA, cv2.INTER_NEAREST]))
        # Upscale back to original size
        image = cv2.resize(downscaled, (w, h), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))

    # --- Perspective transform (15% probability) ---
    if random.random() < 0.15:
        image = perspective_transform(image, max_warp=0.02)

    return image


def add_light_noise(image: np.ndarray) -> np.ndarray:
    if random.random() < 0.20:
        image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.3, 0.8))
    if random.random() < 0.25:
        sigma = random.uniform(2.0, 8.0)
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.30:
        contrast = random.uniform(0.85, 1.15)
        brightness = random.uniform(-8, 8)
        image = np.clip(
            image.astype(np.float32) * contrast + brightness,
            0,
            255,
        ).astype(np.uint8)
    return image


# ---------------------------------------------------------------------------
# V2.1 data fixes. Keep this block identical in OCR-CRNN-AksaraJawa and
# OCR-CRNN-AksaraSunda (the two repos are copy-paste twins).
# Tunable through environment variables, so run_all.sh / Kaggle can override.
# ---------------------------------------------------------------------------
def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Inference (OCR-AksaraTest ocr_service.dart and inference/predict.py) always
# normalizes to white ink on black. V2 used to invert ~75% of samples to dark ink
# on light, which the model would never see at inference time.
LIGHT_BG_RATIO = _env_float("LIGHT_BG_RATIO", 0.0)
# Javanese only: share of lines rendered as printed scriptio continua (no word
# spaces, pasangan across word boundaries), as in real books and NusaAksara.
CONTINUOUS_RATIO = _env_float("CONTINUOUS_RATIO", 0.75)
# Share of samples passed through the same Otsu + ink-crop + fit-to-canvas the app
# applies before invoking the model, so train and inference see the same scale.
INFERENCE_LIKE_RATIO = _env_float("INFERENCE_LIKE_RATIO", 0.35)
# Share of corpus lines whose spelling is varied before rendering (V2.3); 0 disables.
SPELLING_VARIATION_RATIO = _env_float("SPELLING_VARIATION_RATIO", 1.0)
# V2.4 (audit on real scans, 2026-12-22): share of lines rendered by data/realistic.py, share of
# corpus lines taken from Wikisource, and share of old-print looks (halftone paper, slanted type).
REALISTIC_RATIO = _env_float("REALISTIC_RATIO", 0.8)
WIKISOURCE_RATIO = _env_float("WIKISOURCE_RATIO", 0.8)
OLD_PRINT_RATIO = _env_float("OLD_PRINT_RATIO", 0.35)
REAL_REPEAT = int(_env_float("REAL_REPEAT", 2))  # copies of every scanned training line
SYNTH_PUNCTUATION = [".", ",", "-", "?", "!", ":"]


@lru_cache(maxsize=None)
def font_codepoints(path_str: str) -> frozenset[int]:
    try:
        font = TTFont(path_str, lazy=True, fontNumber=0)
        codepoints: set[int] = set()
        for table in font["cmap"].tables:
            codepoints.update(table.cmap.keys())
        return frozenset(codepoints)
    except Exception:
        return frozenset()


@lru_cache(maxsize=None)
def _ink(path_str: str, text: str) -> tuple[int, tuple | None]:
    """Ink pixel count and bbox of `text` rendered at 48px (Raqm shaping)."""
    font = ImageFont.truetype(path_str, 48)
    img = Image.new("L", (520, 240), 0)
    ImageDraw.Draw(img).text((60, 60), text, fill=255, font=font)
    return int(np.count_nonzero(np.asarray(img))), img.getbbox()


@lru_cache(maxsize=None)
def font_draws(path_str: str, ch: str) -> bool:
    """True if the font visibly draws `ch`. Marks are tested attached to a base
    letter (some fonts draw cecak only on a base); ARDemakbeta, for example,
    has a cmap entry for panyangga but draws nothing for it."""
    if unicodedata.category(ch) in ("Mn", "Mc"):
        base = "\uA98F" if 0xA980 <= ord(ch) <= 0xA9DF else "\u1B8A"
        return _ink(path_str, base + ch)[0] > _ink(path_str, base)[0] + 8
    return _ink(path_str, ch)[0] > 8


@lru_cache(maxsize=None)
def font_stacks_pasangan(path_str: str) -> bool:
    """True if pangkon + consonant is shaped as a pasangan stacked under the base.

    Basa_-_Jan, TuladhaJejeg_gr and nyk Ngayogyan New Italic draw a visible
    pangkon and a full second letter side by side (width ratio 2.7-3.1 vs <=1.5
    for shaping fonts), which would teach the model wrong pasangan shapes.
    """
    _, single = _ink(path_str, "\uA9A4")               # ꦤ
    _, pair = _ink(path_str, "\uA9A4\uA9C0\uA9A0")     # ꦤ꧀ꦠ
    if not single or not pair:
        return False
    sw, sh = single[2] - single[0], single[3] - single[1]
    pw, ph = pair[2] - pair[0], pair[3] - pair[1]
    return pw < 2.0 * sw and ph > 1.5 * sh


def _ink_mask(path_str: str, text: str) -> np.ndarray:
    """Boolean ink image of `text` at 56px, cropped horizontally to its ink."""
    font = ImageFont.truetype(path_str, 56)
    img = Image.new("L", (1000, 260), 0)
    ImageDraw.Draw(img).text((100, 80), text, fill=255, font=font)
    ink = np.asarray(img) > 128
    cols = np.nonzero(ink.any(axis=0))[0]
    return ink[:, cols[0]:cols[-1] + 1] if len(cols) else ink[:, :0]


def _similar(a: np.ndarray, b: np.ndarray) -> float:
    """Best IoU of two equally sized ink masks over a small horizontal shift."""
    best = 0.0
    for shift in range(-3, 4):
        moved = np.roll(b, shift, axis=1)
        best = max(best, (a & moved).sum() / max(1, (a | moved).sum()))
    return float(best)


@lru_cache(maxsize=None)
def font_places_prebase(path_str: str, before: str, cluster: str, mark: str) -> bool:
    """True if `mark` (taling, panaelaeng) is drawn between `before` and `cluster`.

    Broken fonts draw it after its letter, or in front of the whole word, so the
    image no longer matches the label order.
    """
    left, right = _ink_mask(path_str, before), _ink_mask(path_str, cluster)
    whole = _ink_mask(path_str, before + cluster + mark)
    if not left.shape[1] or not right.shape[1] or whole.shape[1] <= max(left.shape[1], right.shape[1]):
        return False
    lw, rw = max(4, int(left.shape[1] * 0.85)), max(4, int(right.shape[1] * 0.85))
    return (_similar(left[:, :lw], whole[:, :lw]) > 0.7
            and _similar(right[:, -rw:], whole[:, -rw:]) > 0.7)


@lru_cache(maxsize=None)
def font_places_above(path_str: str, base: str, mark: str) -> bool:
    """True if a mark on the second of two letters is drawn over the second one."""
    font = ImageFont.truetype(path_str, 56)

    def render(text: str) -> np.ndarray:
        img = Image.new("L", (600, 260), 0)
        ImageDraw.Draw(img).text((100, 80), text, fill=255, font=font)
        return np.asarray(img) > 128

    plain = render(base * 2)
    cols = np.nonzero(plain.any(axis=0))[0]
    extra = np.nonzero(render(base * 2 + mark) & ~plain)[1]
    return bool(len(cols) and len(extra) and extra.mean() > (cols[0] + cols[-1]) / 2)


@lru_cache(maxsize=None)
def font_wraps_cakra(path_str: str) -> bool:
    """False if cakra is drawn as a separate stroke after its letter."""
    base, joined = _ink_mask(path_str, "\uA9A4"), _ink_mask(path_str, "\uA9A4\uA9BF")
    width = base.shape[1]
    return not (joined.shape[1] > width and _similar(base, joined[:, :width]) > 0.9)


def font_places_marks(path_str: str, text: str) -> bool:
    """True if every sandhangan in `text` lands where the label order says."""
    chars = set(text)
    if chars & {"\uA9BA", "\uA9BB"} and not font_places_prebase(path_str, "\uA9B2", "\uA98F", "\uA9BA"):
        return False
    if chars & set("\uA9B6\uA9B7\uA9BC\uA981\uA982\uA980") and not font_places_above(path_str, "\uA9A4", "\uA9B6"):
        return False
    if chars & {"\uA9BF", "\uA9BD"} and not font_wraps_cakra(path_str):
        return False
    if "\u1BA6" in chars:
        if not font_places_prebase(path_str, "\u1B92", "\u1B8A", "\u1BA6"):
            return False
        for medial in "\u1BA1\u1BA2\u1BA3\u1BAC\u1BAD":
            if medial + "\u1BA6" in text and not font_places_prebase(path_str, "\u1B92", "\u1B8A" + medial, "\u1BA6"):
                return False
    if chars & set("\u1BA4\u1BA8\u1BA9\u1B80\u1B81") and not font_places_above(path_str, "\u1B94", "\u1BA4"):
        return False
    return True


# Letters a careless font may draw with the very same shape. A font that does gives the model
# one picture with two different targets (Codex review: Djoharudin_beta draws dha = dda = dha
# murda, Hanjuang ja = za, pa = fa = va and . , - ? ! alike; 17 of 39 Sunda stress errors
# "full stop read as comma" were Hanjuang). Such a font is not used for text holding them.
CONFUSABLE_GROUPS = (
    "\uA99D\uA99E\uA9A3",        # ꦝ ꦞ ꦣ
    "\uA9A2\uA9A4",              # ꦢ ꦤ
    "\uA9A0\uA99B",              # ꦠ ꦛ
    "\uA9A5\uA9A6",              # ꦥ ꦦ
    "\uA9A9\uA9A5",              # ꦩ ꦥ
    "\u1B8F\u1B90",              # ᮏ ᮐ
    "\u1B95\u1B96\u1B97",        # ᮕ ᮖ ᮗ
    "\u1BA9\u1BA8",              # ᮩ ᮨ
    ".,-?!:",
)
_CONFUSABLE = {ch: grp for grp in CONFUSABLE_GROUPS for ch in grp}


def _glyph(path_str: str, ch: str) -> np.ndarray:
    """Ink of `ch` alone; a vowel sign is drawn on a base letter and the base's ink removed (else
    the base dominates the comparison and every pair of marks looks alike)."""
    if unicodedata.category(ch) in ("Mn", "Mc"):
        base = "\uA98F" if 0xA980 <= ord(ch) <= 0xA9DF else "\u1B8A"
        font = ImageFont.truetype(path_str, 56)

        def render(text: str) -> np.ndarray:
            img = Image.new("L", (600, 260), 0)
            ImageDraw.Draw(img).text((100, 80), text, fill=255, font=font)
            return np.asarray(img) > 128

        mark = render(base + ch) & ~render(base)
        cols = np.nonzero(mark.any(axis=0))[0]
        return mark[:, cols[0]:cols[-1] + 1] if len(cols) else mark[:, :0]
    return _ink_mask(path_str, ch)


@lru_cache(maxsize=None)
def font_distinct(path_str: str, ch: str) -> bool:
    """False if the font draws `ch` exactly like another letter of its confusable group."""
    a = _glyph(path_str, ch)
    for other in _CONFUSABLE.get(ch, ""):
        if other == ch or not font_draws(path_str, other):
            continue
        b = _glyph(path_str, other)
        if a.shape == b.shape and a.any() and _similar(a, b) > 0.97:
            return False
    return True


def has_jawa_pasangan(text: str) -> bool:
    return any(
        a == "\uA9C0" and 0xA984 <= ord(b) <= 0xA9B2
        for a, b in zip(text, text[1:])
    )


def fonts_covering(text: str, font_paths: list[Path]) -> list[Path]:
    """Fonts that render every visible character of `text` as the label says:
    present in the cmap (no tofu), visibly drawn, pasangan stacked, and every
    sandhangan on the right side of the right letter."""
    needed = {
        ch for ch in text
        if not ch.isspace() and unicodedata.category(ch)[0] != "C"
    }
    needs_pasangan = has_jawa_pasangan(text)
    covering = []
    for path in font_paths:
        path_str = str(path)
        if not {ord(ch) for ch in needed} <= font_codepoints(path_str):
            continue
        if not all(font_draws(path_str, ch) for ch in needed):
            continue
        if not all(font_distinct(path_str, ch) for ch in needed if ch in _CONFUSABLE):
            continue
        if needs_pasangan and not font_stacks_pasangan(path_str):
            continue
        if not font_places_marks(path_str, text):
            continue
        covering.append(path)
    return covering


def strip_latin_punctuation(text: str) -> str:
    kept = "".join(ch for ch in text if ch.isspace() or ord(ch) >= 0x0900)
    return " ".join(kept.split())


def _jawa_syllable_starts(text: str) -> list[int]:
    """Indices where a Javanese cluster starts: a base letter not stacked as a
    pasangan (i.e. not preceded by pangkon U+A9C0), or a pada/punctuation mark."""
    starts = []
    for i, ch in enumerate(text):
        code = ord(ch)
        is_base = 0xA984 <= code <= 0xA9B2 or 0xA9D0 <= code <= 0xA9D9
        is_pada = 0xA9C1 <= code <= 0xA9CF
        if (is_base and (i == 0 or text[i - 1] != "\uA9C0")) or is_pada:
            starts.append(i)
    return starts


def crop_continuous_jawa(text: str, min_len: int = 10, max_len: int = 40) -> str:
    """Random window of a no-space line, cut on cluster boundaries.

    The app splits long lines into chunks before recognition, so the model never
    sees a 70-character continuous line squeezed into 512px (glyphs ~10px high).
    """
    if len(text) <= max_len:
        return text
    if min_len >= len(text):
        return text
    starts = _jawa_syllable_starts(text)
    if len(starts) < 3:
        return text
    target = random.randint(min_len, max_len)
    begin_choices = [s for s in starts if s <= len(text) - min_len] or starts[:1]
    begin = random.choice(begin_choices)
    ends = [s for s in starts if s > begin and s - begin <= target]
    end = ends[-1] if ends else len(text)
    return text[begin:end]


_JAWA_MURDA = {
    "\uA98F": "\uA991", "\uA992": "\uA993", "\uA9A0": "\uA9A1", "\uA9A4": "\uA99F",
    "\uA9A5": "\uA9A6", "\uA9A7": "\uA9A8", "\uA9B1": "\uA9AF",
}


def _vary_jawa_spelling(text: str) -> str:
    use_murda = random.random() < 0.20
    out: list[str] = []
    for i, ch in enumerate(text):
        stacked = bool(out) and out[-1] == "\uA9C0"  # pasangan of the previous letter
        if ch == "\uA9BA" and text[i + 1:i + 2] != "\uA9B4" and random.random() < 0.5:
            # taling -> pepet, with the spellings that replace ra/la/cakra + pepet
            before = out[-1] if out else ""
            base_is_stacked = len(out) > 1 and out[-2] == "\uA9C0"
            if before == "\uA9BF":
                out[-1] = "\uA9BD"  # cakra + pepet -> cakra keret
            elif before == "\uA9AB" and not base_is_stacked:
                out[-1] = "\uA989"  # pa cerek
            elif before == "\uA9AD" and not base_is_stacked:
                out[-1] = "\uA98A"  # nga lelet
            else:
                out.append("\uA9BC")
            continue
        if ch == "\uA9A2" and random.random() < 0.30:
            ch = "\uA99D"  # da -> dda
        elif ch == "\uA9A0" and random.random() < 0.04:
            ch = "\uA99B"  # ta -> tta
        elif use_murda and not stacked and ch in _JAWA_MURDA and random.random() < 0.20:
            ch = _JAWA_MURDA[ch]
        out.append(ch)
    return "".join(out)


def _vary_sunda_spelling(text: str) -> str:
    swaps = {"\u1BA8": ("\u1BA6", 0.5), "\u1B88": ("\u1B86", 0.6)}  # e -> é (sign, letter)
    return "".join(
        swaps[ch][0] if ch in swaps and random.random() < swaps[ch][1] else ch
        for ch in text
    )


def vary_spelling(script: str, text: str) -> str:
    """Swap letters the corpus can never contain into a corpus line.

    NusaX is plain Latin: it writes é/ê/e alike and has no dh/th or murda, so the
    transliterated text has zero pepet, ꦝ, ꦉ, ꦊ, ꦽ and murda (Jawa) and zero ᮦ/ᮆ
    (Sunda), although they are common in print. OCR needs the shapes, not correct
    spelling; labels are derived from the returned text.
    """
    if random.random() >= SPELLING_VARIATION_RATIO:
        return text
    return _vary_jawa_spelling(text) if script == "jawa" else _vary_sunda_spelling(text)


# V2.5: share of corpus lines in which one or two letters are swapped for the letter they are
# most often misread as (NusaAksara V2.4 errors). The swapped word is no real word, so the model
# must read the shape instead of guessing from the language. Not ᮏ/ᮐ: ᮐ is a loan letter kept
# rare on purpose (see the Sunda weights). Set MINIMAL_PAIR_RATIO=0 to switch off.
MINIMAL_PAIR_RATIO = _env_float("MINIMAL_PAIR_RATIO", 0.1)
MINIMAL_PAIRS = {
    "jawa": {"\uA9A2": "\uA9A4", "\uA9A4": "\uA9A2",   # ꦢ ꦤ
             "\uA9A9": "\uA9A5", "\uA9A5": "\uA9A9",   # ꦩ ꦥ
             "\uA9B6": "\uA9BC", "\uA9BC": "\uA9B6"},  # wulu ꦶ, pepet ꦼ
    "sunda": {"\u1BA9": "\u1BA8", "\u1BA8": "\u1BA9",  # ᮩ ᮨ
              "\u1B95": "\u1B96"},                     # ᮕ -> ᮖ (pa read as fa)
}


def swap_minimal_pair(script: str, text: str) -> str:
    if random.random() >= MINIMAL_PAIR_RATIO:
        return text
    pairs = MINIMAL_PAIRS[script]
    spots = [i for i, ch in enumerate(text) if ch in pairs]
    if not spots:
        return text
    chars = list(text)
    for i in random.sample(spots, min(len(spots), random.randint(1, 2))):
        chars[i] = pairs[chars[i]]
    return "".join(chars)


def crop_wikisource(script: str, text: str) -> str:
    """A piece as long as a real line (NusaAksara: 1-60 characters, median 29 Jawa / 10 Sunda)."""
    if script == "jawa":
        lo = random.choice([2, 8, 20, 30])
        return crop_continuous_jawa(text, lo, random.randint(lo + 4, 58)) if len(text) > lo + 4 else text
    words = text.split()
    n = random.choice([1, 2, 3, 5, 7, 9, 11])
    at = random.randint(0, max(0, len(words) - n))
    return swap_minimal_pair(script, vary_spelling(script, " ".join(words[at: at + n])))


def compose_line(script: str, vocab: ScriptVocab, word_texts: list[str], natural: dict | None) -> str:
    """Final text to render; labels are always derived from it (vocab.text_to_labels)."""
    if natural is not None and natural.get("wikisource"):
        kept = "".join(ch for ch in natural["unicode"] if ch in vocab.char_to_label or ch == " ")
        return crop_wikisource(script, kept)
    if natural is not None:
        if script == "jawa":
            continuous = natural.get("unicode_continuous")
            if continuous and random.random() < CONTINUOUS_RATIO:
                return swap_minimal_pair(script, vary_spelling(script, crop_continuous_jawa(continuous)))
            return swap_minimal_pair(script, vary_spelling(script, natural["unicode"]))
        raw = natural.get("unicode_raw") or natural["unicode"]
        kept = "".join(ch for ch in raw if ch in vocab.char_to_label or ch.isspace())
        return swap_minimal_pair(script, vary_spelling(script, " ".join(kept.split())))
    if script == "jawa":
        return ("" if random.random() < CONTINUOUS_RATIO else " ").join(word_texts)
    punctuation = [p for p in SYNTH_PUNCTUATION if p in vocab.char_to_label]
    words = []
    for w in word_texts:
        roll = random.random()
        if roll < 0.04 and '"' in vocab.char_to_label:
            w = f'"{w}"'
        elif roll < 0.07 and "(" in vocab.char_to_label:
            w = f"({w})"
        if punctuation and random.random() < 0.12:
            w += random.choice(punctuation)
        words.append(w)
    return " ".join(words)


def motion_blur(image: np.ndarray) -> np.ndarray:
    k = random.choice([3, 5, 7, 9])
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(image, -1, kernel)


def jpeg_artifacts(image: np.ndarray) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, random.randint(15, 60)])
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if ok else image


def low_resolution(image: np.ndarray) -> np.ndarray:
    h, w = image.shape
    scale = random.uniform(1.5, 3.5)
    small = cv2.resize(
        image, (max(32, int(w / scale)), max(8, int(h / scale))),
        interpolation=random.choice([cv2.INTER_AREA, cv2.INTER_NEAREST]),
    )
    return cv2.resize(small, (w, h), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))


def degrade_camera(image: np.ndarray) -> np.ndarray:
    """Phone-photo degradations on top of add_noise (camera_simulated profile)."""
    if random.random() < 0.25:
        image = motion_blur(image)
    if random.random() < 0.20:
        image = low_resolution(image)
    if random.random() < 0.30:
        image = jpeg_artifacts(image)
    return image


def inference_like_preprocess(image: np.ndarray) -> np.ndarray:
    """Mirror the app's line preprocessing (ocr_service.dart _preprocessLineImage).

    Input/output: white ink on dark background, CANVAS_H x CANVAS_W. Otsu separates
    ink, then either a hard mask (Python harness) or the Dart soft stretch is kept;
    the ink bbox (+4px) is scaled to fit (H-12) x (W-20) and centered on black.
    """
    otsu, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if random.random() < 0.5:
        ink = binary
    else:
        stretched = (image.astype(np.int32) - int(otsu)) * 255 // (255 - int(otsu) + 1)
        ink = np.where(image >= otsu, np.clip(stretched, 0, 255), 0).astype(np.uint8)
    coords = np.argwhere(ink > 15)
    if coords.size == 0:
        return image
    (y0, x0), (y1, x1) = coords.min(axis=0), coords.max(axis=0)
    pad = 4
    crop = ink[max(0, y0 - pad): y1 + pad + 1, max(0, x0 - pad): x1 + pad + 1]
    ch, cw = crop.shape
    scale = min((CANVAS_H - 12) / ch, (CANVAS_W - 20) / cw)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    x, y = (CANVAS_W - nw) // 2, (CANVAS_H - nh) // 2
    canvas[y: y + nh, x: x + nw] = resized
    return canvas



# --- V2.2: robustness found missing by scratch/synthetic_stress.py (2026-12-21) ---------
# Fonts held out from training read ~12 points worse than training fonts, and photos make
# strokes thicker/thinner. Vary stroke weight and slant so glyph identity, not one font's
# exact outline, is what the model learns.
GLYPH_VARIATION_RATIO = _env_float("GLYPH_VARIATION_RATIO", 0.35)


def vary_glyph_shape(image: np.ndarray, font_size: int) -> np.ndarray:
    """White ink on a dark canvas: dilate = bolder, erode = lighter, shear = italic slant."""
    roll = random.random()
    if roll < 0.45:
        k = 2 if font_size < 28 else random.choice([2, 3])
        image = cv2.dilate(image, np.ones((k, k), np.uint8))
    elif roll < 0.65 and font_size >= 26:  # small text would lose thin marks (cecak, wulu)
        image = cv2.erode(image, np.ones((2, 2), np.uint8))
    if random.random() < 0.4:
        h, w = image.shape
        shear = random.uniform(-0.22, 0.22)
        matrix = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        image = cv2.warpAffine(image, matrix, (w, h), borderValue=int(np.median(image)))
    return image


# Real line crops also hold things that are not their text: descenders / pasangan /
# sandhangan of the neighbouring lines and page or screen edges. Unseen in training, these
# were read as extra characters at the start/end of a line (stress test "edge": 19% -> the
# model invents sandhangan). Labels stay the same, so the model learns to ignore them.
CLUTTER_RATIO = _env_float("CLUTTER_RATIO", 0.15)
_CLUTTER_POOL: list[np.ndarray] = []


def remember_for_clutter(image: np.ndarray) -> None:
    _CLUTTER_POOL.append(image)
    if len(_CLUTTER_POOL) > 64:
        _CLUTTER_POOL.pop(0)


def _ink_rows(image: np.ndarray) -> tuple[int, int] | None:
    rows = np.where((image > int(np.median(image)) + 40).any(axis=1))[0]
    return (int(rows.min()), int(rows.max())) if rows.size else None


def add_clutter(image: np.ndarray) -> np.ndarray:
    """Fragment of another line in the empty band above/below the text, or a side bar."""
    h, w = image.shape
    out = image.copy()
    own = _ink_rows(out)
    if own is not None and _CLUTTER_POOL and random.random() < 0.7:
        top_room, bottom_room = own[0] - 2, h - own[1] - 3
        src = random.choice(_CLUTTER_POOL)
        src_rows = _ink_rows(src)
        at_top = top_room >= bottom_room
        room = top_room if at_top else bottom_room
        if src_rows is not None and room >= 3:
            frag_h = random.randint(3, min(room, max(3, h // 4)))
            # bottom of the line above goes on top; top of the line below goes at the bottom
            strip = src[src_rows[1] - frag_h + 1: src_rows[1] + 1] if at_top else src[src_rows[0]: src_rows[0] + frag_h]
            strip = np.roll(strip, random.randint(-w // 3, w // 3), axis=1)
            region = out[:frag_h] if at_top else out[h - frag_h:]
            np.maximum(region, strip[: region.shape[0]], out=region)
            return out
    bar_w = random.randint(2, 7)
    x = 0 if random.random() < 0.5 else w - bar_w
    out[:, x: x + bar_w] = random.randint(150, 255)
    return out


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by a small angle, filling borders with black."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rotated


def render_text_with_kerning(
    draw: ImageDraw.Draw,
    chars_unicode: list[str],
    font: ImageFont.FreeTypeFont,
    start_x: int,
    start_y: int,
    text_intensity: int,
    word_boundaries: list[int] | None = None,
) -> None:
    """Render characters one by one with random kerning variation.

    Parameters
    ----------
    draw : ImageDraw.Draw
        PIL drawing context.
    chars_unicode : list[str]
        List of unicode characters to render.
    font : ImageFont.FreeTypeFont
        Font to use for rendering.
    start_x, start_y : int
        Starting coordinates.
    text_intensity : int
        Grayscale intensity for text (0-255).
    word_boundaries : list[int] | None
        Indices in chars_unicode where a word boundary (space) should be inserted.
    """
    cursor_x = start_x
    for idx, ch in enumerate(chars_unicode):
        # Add word spacing at boundaries
        if word_boundaries and idx in word_boundaries:
            cursor_x += random.randint(6, 14)  # word space

        draw.text((cursor_x, start_y), ch, fill=text_intensity, font=font)
        bbox = draw.textbbox((0, 0), ch, font=font)
        char_w = bbox[2] - bbox[0]
        # Random kerning: normal advance ± 0-3px
        kerning_offset = random.randint(-3, 3)
        cursor_x += char_w + kerning_offset


def generate_samples(
    script: str,
    split: str,
    num_samples: int,
    output_dir: Path,
    vocab: ScriptVocab,
    natural_ratio: float = 0.5,
    first_index: int = 0,
) -> list[dict]:
    if not 0.0 <= natural_ratio <= 1.0:
        raise ValueError("natural_ratio must be between 0.0 and 1.0")
    if not features.check("raqm"):
        # Without Raqm, Pillow lays glyphs out left to right with no shaping:
        # pasangan are not stacked and sandhangan land beside (not above/below)
        # their base letter, so images silently stop matching their labels.
        raise RuntimeError(
            "Pillow was built without Raqm (libraqm + FriBiDi + HarfBuzz); "
            "Javanese/Sundanese text cannot be shaped. Install a Pillow wheel with "
            "Raqm support or the system libraries before generating data."
        )

    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    font_paths = FONTS_MAP[script]
    # Filter out fonts that don't exist
    font_paths = [p for p in font_paths if p.exists()]
    font_paths = font_split(font_paths, split)
    if not font_paths:
        raise RuntimeError(f"No valid fonts found for script '{script}'")

    metadata = []
    natural_records = load_natural_corpus(split)
    wikisource_records = load_wikisource(split)
    if natural_ratio > 0.0 and not natural_records:
        raise RuntimeError(
            f"Natural corpus is missing for split '{split}' at {CORPUS_DIR}"
        )

    if first_index == 0:
        print(f"{script} {split}: {len(font_paths)} fonts, NusaX {len(natural_records)} + Wikisource "
              f"{len(wikisource_records)} text records (corpus ratio {natural_ratio:.0%})", flush=True)

    for i in range(first_index, first_index + num_samples):
        profile_roll = random.random()
        if profile_roll < natural_ratio:
            sample_profile = "natural"
        elif profile_roll < natural_ratio + (1.0 - natural_ratio) / 2.0:
            sample_profile = "hard_negative"
        else:
            sample_profile = "camera_simulated"

        # 1. Generate realistic syllable sequences (max length 24)
        while True:
            chosen_labels = []
            word_texts = []
            word_label_counts = []  # track number of labels per word for kerning
            sample_source = sample_profile
            natural = None

            if sample_profile == "natural":
                natural = random.choice(
                    wikisource_records if wikisource_records and random.random() < WIKISOURCE_RATIO else natural_records)
                chosen_labels = list(natural["labels"])
                word_texts = natural["unicode"].split()
                word_label_counts = [
                    sum(1 for char in word if char in vocab.char_to_label)
                    for word in word_texts
                ]
                sample_source = natural.get("source", "natural")
            elif script == "jawa":
                # Keep a small targeted slice; natural corpus is the primary language source.
                if sample_profile != "hard_negative" and random.random() < 0.10:
                    TARGET_SENTENCES = [
                        "ꦈꦫꦶꦥ꧀ ꦆꦏꦸ ꦩꦸꦁ ꦱꦮꦁ ꦱꦶꦤꦮꦁ꧉",
                        "ꦈꦫꦶꦥ꧀ ꦆꦏꦸ ꦈꦫꦸꦥ꧀꧈",
                        "꧋ꦈꦫꦶꦥ꧀ ꦤꦁ ꦢꦸꦚꦺꦴ ꦆꦏꦸ ꦱꦏ꧀ꦗꦤꦺ ꦩꦸꦁ ꦱꦼꦥꦶꦱꦤ꧀꧈",
                        "꧋ꦄꦮꦏ꧀ꦩꦸ ꦏꦸꦢꦸ ꦱꦼꦏꦺꦴꦭꦃ꧈ ꦩꦼꦤ꧀ ꦢꦢꦶ ꦈꦮꦺꦴꦁ꧉",
                        "ꦮꦺꦴꦁ ꦱꦧꦂ ꦉꦗꦼꦏꦶꦤꦺ ꦗꦼꦩ꧀ꦧꦂ꧉",
                        "ꦦꦫꦶꦩꦺꦴ ꦆꦁ ꦥꦤ꧀ꦢꦸꦩ꧀꧈",
                        "꧋ꦎꦗꦺꦴ ꦢꦸꦩꦺꦃ ꦏꦫꦺꦴ ꦱꦼꦏ꧀ ꦱꦻꦏꦶ꧈ ꦈꦫꦶꦥ꧀ ꦤꦁ ꦢꦸꦚꦺꦴ ꦆꦏꦸ ꦩꦸꦁ ꦱꦼꦩꦼꦤ꧀ꦠꦫ꧉",
                        "꧋ꦱꦺꦴꦥꦺꦴ ꦱꦶꦁ ꦤꦤ꧀ꦢꦸꦂ ꦪꦺꦴ ꦏꦸꦮꦶ ꦱꦶꦁ ꦧꦏꦭ꧀ ꦩꦤꦺꦤ꧀ ꦲꦱꦶꦭ꧀꧈",
                        "꧋ꦥ꦳ꦺꦴꦏꦸꦱ꧀‌ ꦎꦗꦺꦴ ꦒꦸꦪꦺꦴꦤ꧀ ꦮꦌ꧉ ꦩꦼꦤ꧀ ꦒꦮꦺꦪꦤꦺ ꦄꦼꦁꦒꦭ꧀ ꦫꦩ꧀ꦥꦸꦁ꧉",
                        "꧋ꦤꦼꦏ꧀ ꦄꦫꦺꦥ꧀ ꦈꦫꦶꦥ꧀ ꦄꦼ ꦠꦼꦤ꧀ꦠꦿꦼꦩ꧀‌ ꦪꦺꦴ ꦱ꧀ꦲꦺꦴꦭꦮꦠ꧀꧈",
                        "꧋ꦩꦼꦂꦒꦺꦴ ꦱꦼꦁ ꦔ꧀ꦒꦮꦺ ꦈꦫꦶꦥ꧀ ꦭꦸꦮꦶꦃ ꦔꦼꦂꦠꦶ ꦱꦼꦏꦺꦴ ꦄꦮꦏ꧀ꦩꦸ꧉",
                        "ꦥꦶꦪꦺ ꦏꦧꦫꦺ꧈ ꦤ꧀ꦢꦸꦏ꧀?",
                        "ꦤꦩꦶꦤꦺ ꦱꦶꦤ꧀ꦠꦺꦤ꧀‌ ꦕꦃ ꦄꦪꦸ?",
                        "꧋ꦢꦲꦂ ꦄꦼ ꦢꦶꦠꦩ꧀ꦧꦃ꧈ ꦩꦼꦤ꧀ ꦕꦼꦥꦼꦠ꧀ ꦊꦩꦸ꧉",
                        "ꦱꦸꦒꦺꦁ ꦄꦼꦚ꧀ꦗꦁ ꦱꦼꦢꦸꦭꦸꦫꦶꦥꦸꦤ꧀꧈",
                        "꧋ꦱꦻꦏꦶ ꦢꦶꦤ꧀ꦠꦺꦤ꧀ ꦱꦼꦧ꧀ꦠꦸ꧈ ꦮꦪꦲꦺ ꦭꦶꦧꦸꦂ꧉",
                        "ꦱꦼꦩꦺꦴꦒ ꦄꦼꦁꦒꦭ꧀ ꦩꦫꦶ꧉",
                        "ꦥꦶꦪꦺ꧈ ꦄꦼꦤꦏ꧀ ꦗꦩꦤ꧀ꦏꦸ ꦠꦺꦴ?",
                        "ꦢꦲꦂ ꦱꦼꦄꦼꦤ꧀ꦠꦺꦤ꧀ ꦄꦼ ꦩꦮꦺꦴꦤ꧀ ꦔ꧀ꦒꦶꦃ꧉",
                        "ꦱꦸꦒꦺꦁ ꦱꦺꦴꦤ꧀ꦠꦺꦤ꧀ ꦏꦚ꧀ꦕꦏꦸ!",
                        "ꦕꦸꦮꦕ ꦤꦼ ꦕꦼꦫꦃ꧈ ꦏꦺꦴꦪꦺꦴ ꦄꦠꦶ ꦏꦸ꧉",
                        "ꦱꦶꦤꦻꦴ꧈ ꦎꦗꦺꦴ ꦢꦺꦴꦭꦤꦤ꧀ ꦲ꧀ꦥ꧀ ꦮꦌ꧉"
                    ]
                    target_sentence = random.choice(TARGET_SENTENCES)
                    words = target_sentence.split(" ")
                    for word in words:
                        if not word:
                            continue
                        word_labels = []
                        for char in word:
                            if char in vocab.char_to_label:
                                word_labels.append(vocab.char_to_label[char])
                        if word_labels:
                            chosen_labels.extend(word_labels)
                            word_label_counts.append(len(word_labels))
                            word_texts.append("".join([vocab.label_to_char[lbl] for lbl in word_labels]))
                else:
                    # Basic consonants (higher weight) + murda/mahaprana (boosted with 2x presence)
                    basic_consonants = [
                        "ha", "na", "ca", "ra", "ka", "da", "ta", "sa", "wa", "la",
                        "pa", "dha", "ja", "ya", "nya", "ma", "ga", "ba", "tha", "nga"
                    ]
                    murda_consonants = [
                        "qa", "ka_murda", "ga_murda", "ca_murda", "ja_murda", "ja_mahaprana",
                        "tha_murda", "dha_murda", "na_murda", "ta_murda",
                        "da_mahaprana", "pa_murda", "ba_murda", "ra_agung", "sa_murda", "sa_mahaprana"
                    ]
                    # 88% basic, 12% murda/mahaprana. Several murda forms are near
                    # copies of common letters (ꦣ vs ꦝ, ꦜ vs ꦛ); the old 40% boost
                    # made the model read real ꦝ as ꦣ (NusaAksara: 106 of 225).
                    consonants = basic_consonants + murda_consonants  # keep combined for random.choice
                    def pick_consonant():
                        if random.random() < 0.12:
                            return random.choice(murda_consonants)
                        return random.choice(basic_consonants)
                    hard_negative_consonants = ["ha", "ya", "la", "na", "ka", "da", "ba", "nya"]
                    digits = ["angka_0", "angka_1", "angka_2", "angka_3", "angka_4", "angka_5", "angka_6", "angka_7", "angka_8", "angka_9"]
                    
                    # Medial sandhangan
                    medials = ["cakra", "pengkal", "cakra_keret"]
                    # Vowel sandhangan options (taling_tarung and dirga_mure_tarung are combos, handled below)
                    vowels = [
                        "wulu", "wulu", "suku", "suku", "pepet",          # common vowels (2x weight)
                        "taling", "taling", "taling_tarung",              # taling variants
                        "dirga_mure", "dirga_mure_tarung",                # rare vowels
                        "wulu_melik", "suku_mendut", "tolong"             # very rare
                    ]
                    # Final sandhangan
                    finals = ["cecak", "layar", "wignyan", "panyangga", "pangkon"]
                    rekan_bases = ["ka", "pa", "da", "ga", "ja", "wa"]
                    punctuation = [
                        "pada_lingsa", "pada_lungsi", "adeg_adeg", "pada_pangkat", "tanda_tanya",
                        "rerenggan_left", "rerenggan_right", "pada_andap", "pada_madya", "pada_luhur",
                        "pada_windu", "pada_adeg", "piseleh_left", "piseleh_right",
                        "pada_tirta_tumetes", "pada_isen_isen"
                    ]

                    # Hard-negative samples force confusing consonants at the start.
                    use_hard_negative = (
                        sample_profile == "hard_negative"
                        or random.random() < 0.15
                    )

                    num_words = random.randint(1, 6)
                    for word_idx in range(num_words):
                        word_labels = []
                        force_hard_start = use_hard_negative and word_idx == 0
                        if not force_hard_start and random.random() < 0.1:
                            num_digits = random.randint(1, 3)
                            for _ in range(num_digits):
                                word_labels.append(random.choice(digits))
                        elif not force_hard_start and random.random() < 0.15:
                            word_labels.append(random.choice([
                                "swara_a", "swara_i", "swara_u", "swara_e", "swara_o",
                                "swara_i_mahaprana", "swara_i_dirga", "pa_cerek", "nga_lelet", 
                                "nga_lelet_raswadi", "swara_ai"
                            ]))
                            if random.random() < 0.5:  # 50% chance to append a second syllable
                                consonant = pick_consonant()
                                word_labels.append(consonant)
                                if random.random() < 0.5:
                                    word_labels.append(random.choice(["wulu", "suku", "cecak", "layar", "wignyan"]))
                        else:
                            num_syllables = random.randint(1, 4)
                            for syl_idx in range(num_syllables):
                                # Hard negative: first consonant of first word
                                if use_hard_negative and word_idx == 0 and syl_idx == 0:
                                    consonant = random.choice(hard_negative_consonants)
                                else:
                                    consonant = pick_consonant()
                                word_labels.append(consonant)
                                if consonant in rekan_bases and random.random() < 0.12:
                                    word_labels.append("cecak_telu")
                                
                                has_cakra_keret = False
                                
                                # 1. 15% chance for medial sandhangan (cakra, pengkal, cakra_keret)
                                if random.random() < 0.15:
                                    m = random.choice(medials)
                                    word_labels.append(m)
                                    if m == "cakra_keret":
                                        has_cakra_keret = True
                                
                                # 2. 60% chance for vowel sandhangan (only if not cakra_keret)
                                has_vowel = False
                                if not has_cakra_keret and random.random() < 0.60:
                                    has_vowel = True
                                    v = random.choice(vowels)
                                    if v == "taling_tarung":
                                        word_labels.extend(["taling", "tarung"])
                                    elif v == "dirga_mure_tarung":
                                        word_labels.extend(["dirga_mure", "tarung"])
                                    else:
                                        word_labels.append(v)
                                
                                # 3. 30% chance for final sandhangan
                                if random.random() < 0.30:
                                    # Panyangga looks like cecak but is rare in real text
                                    # (cecak was read as panyangga 105 times in NusaAksara).
                                    # pangkon kills the vowel: after a vowel sign (or cakra keret)
                                    # it is invalid and the shaper draws a dotted circle (◌) that
                                    # is not in the label
                                    weights = [30, 20, 20, 5, 0 if has_vowel or has_cakra_keret else 25]
                                    f = random.choices(finals, weights=weights)[0]
                                    word_labels.append(f)
                                    if f == "pangkon":
                                        break
                        if random.random() < 0.12:
                            word_labels.append(random.choice(punctuation))
                                        
                        chosen_labels.extend(word_labels)
                        word_label_counts.append(len(word_labels))
                        word_texts.append("".join([vocab.label_to_char[lbl] for lbl in word_labels]))

            else:  # sunda
                consonants = [
                    "nga_ka", "nga_qa", "nga_ga", "nga_nga", "nga_ca", "nga_ja", "nga_za", "nga_nya",
                    "nga_ta", "nga_da", "nga_na", "nga_pa", "nga_fa", "nga_va", "nga_ba", "nga_ma",
                    "nga_ya", "nga_ra", "nga_la", "nga_wa", "nga_sa", "nga_xa", "nga_ha"
                ]
                swara = ["swara_a", "swara_i", "swara_u", "swara_e_accent", "swara_o", "swara_e", "swara_eu"]
                digits = ["digit_0", "digit_1", "digit_2", "digit_3", "digit_4", "digit_5", "digit_6", "digit_7", "digit_8", "digit_9"]
                rarangken = [
                    "rarangken_panghulu", "rarangken_pamepet", "rarangken_panolong", "rarangken_panyuku",
                    "rarangken_paneleng", "rarangken_paneuleung", "rarangken_panyecek", "rarangken_panglayar",
                    "rarangken_pangwisad", "rarangken_pamingkal", "rarangken_panyakra", "rarangken_panyiku",
                    "rarangken_paten"
                ]

                num_words = random.randint(1, 6)
                for _ in range(num_words):
                    word_labels = []
                    if random.random() < 0.1:  # 10% chance to generate digits
                        num_digits = random.randint(1, 3)
                        for _ in range(num_digits):
                            word_labels.append(random.choice(digits))
                    else:
                        num_syllables = random.randint(1, 4)
                        for _ in range(num_syllables):
                            if random.random() < 0.2:  # 20% chance of independent vowel
                                word_labels.append(random.choice(swara))
                            else:
                                consonant = random.choice(consonants)
                                word_labels.append(consonant)
                                if random.random() < 0.6:  # 60% chance to add rarangken
                                    r = random.choice(rarangken)
                                    word_labels.append(r)
                                    if r == "rarangken_paten":
                                        break
                    chosen_labels.extend(word_labels)
                    word_label_counts.append(len(word_labels))
                    word_texts.append("".join([vocab.label_to_char[lbl] for lbl in word_labels]))

            # Render text decides the labels (spaces/punctuation for Sunda, scriptio
            # continua for Jawa), and only fonts that have every glyph are used.
            text_to_render = compose_line(script, vocab, word_texts, natural)
            base_fonts = compatible_font_paths(script, font_paths, vocab.text_to_labels(text_to_render))
            line_fonts = fonts_covering(text_to_render, base_fonts)
            if not line_fonts:
                # Usually Latin punctuation missing from a script-only font.
                text_to_render = strip_latin_punctuation(text_to_render)
                line_fonts = fonts_covering(text_to_render, base_fonts)
                if not line_fonts:
                    continue  # no font draws this text correctly: pick another text
            chosen_labels = vocab.text_to_labels(text_to_render)

            # Restrict total label length so CTC still has enough time steps.
            if chosen_labels and len(chosen_labels) <= MAX_LABEL_LEN:
                break

        # 2a. Line on a printed page, cut out and cleaned like inference (V2.4). Also every line
        # too long for the fixed canvas of path 2 at its smallest font size: there the end of the
        # line was cut off while the label stayed whole (Codex review B3: 88/400 Jawa lines lost ink)
        font_path = random.choice(line_fonts)
        if split != "train" or random.random() < REALISTIC_RATIO or not fits_canvas(str(font_path), text_to_render):
            around = [text_to_render]
            if wikisource_records:
                around = [crop_wikisource(script, random.choice(wikisource_records)["unicode"]) for _ in range(2)]
            img_np = realistic.render(text_to_render, str(font_path), [t for t in around if t.strip()],
                                      old_print=OLD_PRINT_RATIO, clean=split != "train" and i % 2 == 0)
            filename = f"{split}_{i:06d}.png"
            cv2.imwrite(str(split_dir / filename), img_np)
            metadata.append({"filename": f"{split}/{filename}", "labels": chosen_labels, "text": text_to_render,
                             "source": sample_source, "font": font_path.name, "profile": "realistic"})
            continue

        # 2. Draw text using PIL
        canvas_w = CANVAS_W
        canvas_h = CANVAS_H

        # --- Background noise: random low-intensity background (0-30 range) ---
        bg_intensity = random.randint(0, 30) if split == "train" else 0
        pil_img = Image.new("L", (canvas_w, canvas_h), color=bg_intensity)
        draw = ImageDraw.Draw(pil_img)

        # Select random size (expanded range: 16-40); font chosen above
        if sample_profile == "hard_negative" and len(chosen_labels) <= 12:
            font_size = random.randint(28, 42)
        else:
            font_size = random.randint(16, 40)
        font = ImageFont.truetype(str(font_path), font_size)

        # --- Text intensity variation: random white intensity (200-255) ---
        text_intensity = random.randint(200, 255) if split == "train" else 255

        # Disable character-by-character split rendering to keep proper Raqm text shaping
        use_kerning = False

        if use_kerning:
            # Render character by character with random kerning
            # Build list of all unicode chars and identify word boundaries
            all_chars_unicode = []
            word_boundaries = set()
            char_cursor = 0
            for w_idx, wt in enumerate(word_texts):
                chars_in_word = list(wt)
                if w_idx > 0:
                    word_boundaries.add(char_cursor)
                all_chars_unicode.extend(chars_in_word)
                char_cursor += len(chars_in_word)

            # Estimate total width for centering
            total_w = 0
            for ch in all_chars_unicode:
                bbox = draw.textbbox((0, 0), ch, font=font)
                total_w += bbox[2] - bbox[0]
            # Add approximate word spaces
            total_w += len(word_texts) * 10

            # If text too wide, reduce font
            if total_w > canvas_w * 0.9:
                font_size = int(font_size * (canvas_w * 0.9) / total_w)
                font = ImageFont.truetype(str(font_path), max(14, font_size))
                # Recalculate width
                total_w = 0
                for ch in all_chars_unicode:
                    bbox = draw.textbbox((0, 0), ch, font=font)
                    total_w += bbox[2] - bbox[0]
                total_w += len(word_texts) * 10

            shift_x = random.randint(-15, 15) if total_w < canvas_w * 0.8 else 0
            shift_y = random.randint(-6, 6)
            start_x = max(5, (canvas_w - total_w) // 2 + shift_x)

            # Get vertical position from a sample character
            sample_bbox = draw.textbbox((0, 0), all_chars_unicode[0] if all_chars_unicode else "A", font=font)
            text_h = sample_bbox[3] - sample_bbox[1]
            start_y = (canvas_h - text_h) // 2 - sample_bbox[1] + shift_y

            render_text_with_kerning(
                draw, all_chars_unicode, font, start_x, start_y,
                text_intensity, word_boundaries=word_boundaries
            )
        else:
            # Standard rendering (original approach)
            # Calculate text bounding box to center it
            bbox = draw.textbbox((0, 0), text_to_render, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            # If text is wider than canvas, reduce font size
            if text_w > canvas_w * 0.9:
                font_size = int(font_size * (canvas_w * 0.9) / text_w)
                font = ImageFont.truetype(str(font_path), max(14, font_size))
                bbox = draw.textbbox((0, 0), text_to_render, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]

            # Center coordinates with some random shift
            shift_x = random.randint(-15, 15) if text_w < canvas_w * 0.8 else 0
            shift_y = random.randint(-6, 6)

            x = max(10, (canvas_w - text_w) // 2 + shift_x)
            y = (canvas_h - text_h) // 2 - bbox[1] + shift_y
            # keep marks above / pasangan below inside the canvas
            y = min(max(y, 1 - bbox[1]), canvas_h - 1 - bbox[3]) if text_h <= canvas_h - 2 else y

            draw.text((x, y), text_to_render, fill=text_intensity, font=font)

        # Convert to numpy array for CV2 processing
        img_np = np.array(pil_img)
        clean_img_np = img_np.copy()
        glyph_variation = split == "train" and random.random() < GLYPH_VARIATION_RATIO
        if glyph_variation:
            img_np = vary_glyph_shape(img_np, font_size)
        clutter = False
        if split == "train":
            if random.random() < CLUTTER_RATIO:
                img_np = add_clutter(img_np)
                clutter = True
            else:
                remember_for_clutter(img_np)

        # 3. Add rotations and noise
        if split == "train":
            if sample_profile == "camera_simulated":
                if random.random() < 0.8:
                    angle = random.uniform(-4.0, 4.0)
                    img_np = rotate_image(img_np, angle)
                img_np = add_noise(img_np)
            else:
                if random.random() < 0.35:
                    angle = random.uniform(-2.0, 2.0)
                    img_np = rotate_image(img_np, angle)
                img_np = add_light_noise(img_np)
        if split == "train" and sample_profile == "camera_simulated":
            img_np = degrade_camera(img_np)
        augmentation_fallback = not has_visible_text(img_np)
        if augmentation_fallback:
            img_np = clean_img_np
        inference_like = random.random() < INFERENCE_LIKE_RATIO
        if inference_like:
            img_np = inference_like_preprocess(img_np)
        # Polarity must match inference (white ink on black); see LIGHT_BG_RATIO.
        light_background = (not inference_like) and random.random() < LIGHT_BG_RATIO
        if light_background:
            img_np = 255 - img_np

        # Save image file
        filename = f"{split}_{i:06d}.png"
        filepath = split_dir / filename
        cv2.imwrite(str(filepath), img_np)

        # Add metadata entry
        metadata.append({
            "filename": f"{split}/{filename}",
            "labels": chosen_labels,
            "text": text_to_render,
            "source": sample_source,
            "font": font_path.name,
            "light_background": light_background,
            "augmentation_fallback": augmentation_fallback,
            "profile": sample_profile,
            "inference_like": inference_like,
            "glyph_variation": glyph_variation,
            "clutter": clutter,
        })

    return metadata

def _worker(job: tuple) -> list[dict]:
    script, split, count, first, natural_ratio, output_dir, seed = job
    random.seed(seed)
    np.random.seed(seed % 2**32)
    cv2.setNumThreads(1)
    return generate_samples(script, split, count, output_dir, ScriptVocab(script), natural_ratio, first)


def _real_worker(job: tuple) -> list[dict]:
    rows, split, first, output_dir, script, seed = job
    random.seed(seed)
    np.random.seed(seed % 2**32)
    cv2.setNumThreads(1)
    vocab, out = ScriptVocab(script), []
    with tarfile.open(REAL_LINES_DIR / "images.tar") as tar:
        for k, row in enumerate(rows):
            labels = vocab.text_to_labels(row["text"])
            if not labels or len(labels) > MAX_LABEL_LEN:
                continue
            raw = np.frombuffer(tar.extractfile(row["file"]).read(), np.uint8)
            gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            for copy in range(REAL_REPEAT if split == "train" else 1):
                name = f"{split}/real_{first + k:06d}_{copy}.png"
                cv2.imwrite(str(output_dir / name), realistic.augment_real(gray, first=copy == 0))
                out.append({"filename": name, "labels": labels, "text": row["text"], "source": "wikisource_scan",
                            "font": row["file"].split("/")[0], "profile": "real"})
    return out


def add_real_lines(script: str, split: str, output_dir: Path, pool) -> list[dict]:
    """Scanned lines with human transcriptions (data/real_lines, Jawa only for now)."""
    index = REAL_LINES_DIR / f"{split}.jsonl"
    if not index.exists() or REAL_REPEAT < 1:
        return []
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    (output_dir / split).mkdir(parents=True, exist_ok=True)
    step = 400
    jobs = [(rows[a: a + step], split, a, output_dir, script, 77_000 + a) for a in range(0, len(rows), step)]
    return [m for part in pool.imap(_real_worker, jobs) for m in part]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sequence datasets for OCR")
    parser.add_argument("--script", type=str, required=True, choices=["jawa", "sunda"])
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--val-samples", type=int, default=250)
    parser.add_argument("--natural-ratio", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=int(time.time()))
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "data" / "dataset" / args.script
    combined_meta, started = {}, time.time()
    with multiprocessing.Pool(args.workers) as pool:
        for split, total in (("train", args.train_samples), ("val", args.val_samples)):
            step = 500
            jobs = [
                (args.script, split, min(step, total - first), first, args.natural_ratio, output_dir,
                 args.seed + first + (10**7 if split == "val" else 0))
                for first in range(0, total, step)
            ]
            rows = []
            for part in pool.imap(_worker, jobs):
                rows += part
            real = add_real_lines(args.script, split, output_dir, pool)
            combined_meta[split] = rows + real
            print(f"{split}: {len(rows)} rendered + {len(real)} scanned lines, {time.time() - started:.0f}s", flush=True)
    # tf.data shuffles in a small window only, so mix scanned and rendered lines here
    random.Random(args.seed).shuffle(combined_meta["train"])

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(combined_meta, f, ensure_ascii=False)

    print(f"Dataset generated successfully at {output_dir}")


if __name__ == "__main__":
    main()
