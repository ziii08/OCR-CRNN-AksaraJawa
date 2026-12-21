"""Render a text line the way the app meets it: on a page, printed, scanned or photographed,
then cut out and cleaned with the SAME preprocessing that runs before recognition.

Why (audit of V2.3 on real scans, 2026-12-22): the older renderer draws 16-40 px letters
straight on the 512x64 canvas, 65% of them at a size and position inference never produces,
on flat backgrounds. Real input is a 40-110 px line crop with neighbouring lines, rough ink,
dotted (halftone) paper and slanted old type, scaled to fill the canvas.
Image out: white ink on black, CANVAS_H x CANVAS_W, like every other training image.
"""
from __future__ import annotations

import functools
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CANVAS_H, CANVAS_W = 64, 512
DOT_LIMIT = 4.0


# ----------------------------------------------------------------- preprocessing (as inference)
def ink_mask(gray: np.ndarray) -> np.ndarray:
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray <= otsu
    return dark if dark.mean() < 0.5 else ~dark


def dot_density(gray: np.ndarray) -> float:
    _, _, st, _ = cv2.connectedComponentsWithStats(ink_mask(gray).astype(np.uint8), connectivity=8)
    return float((st[1:, cv2.CC_STAT_AREA] <= 6).sum()) / gray.size * 1000


def clean_line(gray: np.ndarray) -> np.ndarray:
    """tools/aksara_lens/server.py: remove_dots + remove_specks (dark ink on light paper)."""
    if dot_density(gray) < DOT_LIMIT:
        return gray
    out = gray
    for sigma in (1.0, 1.5, 2.0, 2.6):
        out = cv2.GaussianBlur(gray, (0, 0), sigma)
        if dot_density(out) < 0.45:
            break
    h = out.shape[0]
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink_mask(out).astype(np.uint8), connectivity=8)
    area = st[:, cv2.CC_STAT_AREA].copy()
    area[0] = 1 << 30
    if (area[1:] > 0.01 * h * h).any():
        out = out.copy()
        out[(area < max(3, 0.0025 * h * h))[lab]] = 255
    return out


def to_canvas(gray: np.ndarray) -> np.ndarray:
    """scratch/nusaaksara_eval.py OCR.preprocess"""
    if gray.mean() > 127:
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, ink = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    canvas = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
    pts = np.argwhere(ink > 15)
    if pts.size == 0:
        return canvas
    (y0, x0), (y1, x1) = pts.min(axis=0), pts.max(axis=0)
    crop = ink[max(0, y0 - 4): y1 + 5, max(0, x0 - 4): x1 + 5]
    h, w = crop.shape
    k = min((CANVAS_H - 12) / h, (CANVAS_W - 20) / w)
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    x, y = (CANVAS_W - nw) // 2, (CANVAS_H - nh) // 2
    canvas[y: y + nh, x: x + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


# ----------------------------------------------------------------- rendering
@functools.lru_cache(maxsize=256)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


def _clusters(text: str) -> list[str]:
    """Pieces that can be moved apart: a base letter with its marks and pasangan (Jawa),
    a letter with its rarangken (Sunda), single punctuation marks, spaces."""
    out: list[str] = []
    for ch in text:
        c = ord(ch)
        joins = bool(out) and out[-1] != " " and (
            0xA980 <= c <= 0xA983 or 0xA9B3 <= c <= 0xA9C0  # Javanese signs
            or (0xA984 <= c <= 0xA9B2 and out[-1][-1] == "\ua9c0")  # pasangan
            or 0x1B80 <= c <= 0x1B82 or 0x1BA1 <= c <= 0x1BAD)  # Sundanese signs
        if joins:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _draw(text: str, font_path: str, size: int, tracking: float = 0.0, space: float = 1.0) -> np.ndarray:
    """White ink on black, tight box. tracking: extra room between letters (x size), as in
    old Javanese type; space: width of a word space relative to the font's."""
    font = _font(font_path, size)
    if tracking or space != 1.0:
        pieces, x = [], 0.0
        for c in _clusters(text):
            if c == " ":
                x += font.getlength(" ") * space
                continue
            pieces.append((c, x))
            x += font.getlength(c) + tracking * size
        pad = size
        img = Image.new("L", (int(x) + 2 * pad, 4 * size), 0)
        d = ImageDraw.Draw(img)
        for c, cx in pieces:
            d.text((pad + cx, int(2.4 * size)), c, font=font, fill=255, anchor="ls")
        a = np.asarray(img)
        ys, xs = np.where(a > 40)
        return a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1] if ys.size else a
    x0, y0, x1, y1 = font.getbbox(text)
    pad = size // 2
    img = Image.new("L", (int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - x0, pad - y0), text, font=font, fill=255)
    a = np.asarray(img)
    ys, xs = np.where(a > 40)
    return a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1] if ys.size else a


def _noise(shape: tuple[int, int], cell: float) -> np.ndarray:
    """smooth random field in about -1..1"""
    h, w = shape
    small = np.random.randn(max(2, int(h / cell) + 1), max(2, int(w / cell) + 1)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _rough_ink(ink: np.ndarray, size: int) -> np.ndarray:
    """Letterpress / photocopy: strokes swell, thin out and break. Returns 0..1."""
    x = ink.astype(np.float32) / 255
    roll = random.random()
    k = max(2, int(round(size * random.uniform(0.015, 0.032))))
    if roll < 0.30:
        x = cv2.dilate(x, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    elif roll < 0.42:
        x = cv2.erode(x, np.ones((2, 2), np.uint8))
    if random.random() < 0.6:
        x = cv2.GaussianBlur(x, (0, 0), size * random.uniform(0.01, 0.035))
        level = random.uniform(0.40, 0.58) + random.uniform(0.02, 0.10) * _noise(x.shape, size * random.uniform(0.06, 0.5))
        x = np.clip((x - level) * random.uniform(4, 14) + 0.5, 0, 1)
    return x


def _warp(x: np.ndarray, size: int, slant: float) -> np.ndarray:
    h, w = x.shape
    m = int(size * 0.7)
    x = cv2.copyMakeBorder(x, m, m, m + int(abs(slant) * h), m + int(abs(slant) * h), cv2.BORDER_CONSTANT, value=0)
    h, w = x.shape
    angle = np.deg2rad(random.gauss(0, 0.5) if random.random() < 0.85 else random.uniform(-2.5, 2.5))
    # keep the ends of long lines inside the crop
    angle = float(np.clip(angle, -0.25 * size / w, 0.25 * size / w)) if w > 12 * size else float(angle)
    sx = random.uniform(0.85, 1.18)
    a = np.float32([[sx, -slant, slant * h / 2], [np.sin(angle), 1, -np.sin(angle) * w / 2]])
    x = cv2.warpAffine(x, a, (int(w * sx) + 1, h))
    if random.random() < 0.3:  # page curl
        h, w = x.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        amp, period = size * random.uniform(0.02, 0.10), w * random.uniform(0.8, 3)
        x = cv2.remap(x, xx, yy + amp * np.sin(2 * np.pi * xx / period + random.uniform(0, 6.3)), cv2.INTER_LINEAR)
    return x


def _halftone(shape: tuple[int, int]) -> np.ndarray:
    """dotted grey of old prints / 1-bit scans, 0 (paper) .. 1 (dot)"""
    h, w = shape
    if random.random() < 0.6:
        p, a = random.uniform(2.0, 4.5), random.uniform(0, np.pi / 2)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = xx * np.cos(a) + yy * np.sin(a), -xx * np.sin(a) + yy * np.cos(a)
        field = np.cos(2 * np.pi * u / p) + np.cos(2 * np.pi * v / p) + 0.5 * np.random.randn(h, w)
    else:
        field = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), random.uniform(0.4, 0.8))
    return (field > np.quantile(field, 1 - random.uniform(0.05, 0.26))).astype(np.float32)


def _similar(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of the ink of two canvases, tolerant to a small shift (specks move the ink box)."""
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2)
    y = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.2)
    norm = float(np.sqrt((x * x).sum() * (y * y).sum())) + 1e-6
    y = cv2.copyMakeBorder(y, 4, 4, 8, 8, cv2.BORDER_CONSTANT, value=0)
    return float(cv2.matchTemplate(y, x, cv2.TM_CCORR).max()) / norm


def _capture(x: np.ndarray, old: bool) -> np.ndarray | None:
    """Ink (0..1) -> paper, dots, blur, noise, camera -> cleaned model input. None = no ink."""
    # capture resolution: real line crops are 40-110 px high (some old scans less)
    target = random.triangular(30, 120, 66)
    k = target / x.shape[0]
    x = cv2.resize(x, (max(12, int(x.shape[1] * k)), max(12, int(x.shape[0] * k))), interpolation=cv2.INTER_AREA)
    h, w = x.shape
    intact = to_canvas((255 - 255 * x).astype(np.uint8)) if x.mean() < 0.5 else None
    paper = random.uniform(185, 255) + random.uniform(0, 14) * _noise((h, w), 60)
    dark = random.uniform(0, 90) if random.random() < 0.8 else random.uniform(90, 140)
    if old and random.random() < 0.6:
        dots = _halftone((h, w))
        level = random.uniform(30, 150)
        paper = paper * (1 - dots) + level * dots
    img = paper * (1 - x) + dark * x
    if random.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 1.3))
    if random.random() < 0.15:
        kernel = np.zeros((5, 5), np.float32)
        cv2.line(kernel, (0, random.randint(0, 4)), (4, random.randint(0, 4)), 1.0)
        img = cv2.filter2D(img, -1, kernel / kernel.sum())
    img = img + np.random.randn(h, w) * random.uniform(0, 12)
    if random.random() < 0.25:  # dust and holes in the ink
        n = int(h * w * random.uniform(0.0003, 0.004))
        img[np.random.randint(0, h, n), np.random.randint(0, w, n)] = random.choice([0, 60, 255])
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(20, 75)])[1], cv2.IMREAD_GRAYSCALE)
    out = to_canvas(clean_line(img))
    if intact is None:
        return None
    return out if _similar(out, intact) >= 0.75 else intact  # damaged beyond reading


def augment_real(gray: np.ndarray, first: bool) -> np.ndarray:
    """A scanned line (dark ink on white, 1 bit, 96 px high) from data/real_lines. The first
    copy stays as scanned; repeats vary slant, stretch, stroke weight, paper and resolution."""
    if first:
        return to_canvas(gray)
    x = 1 - gray.astype(np.float32) / 255
    roll = random.random()
    if roll < 0.25:
        x = cv2.dilate(x, np.ones((2, 2), np.uint8))
    elif roll < 0.40:
        x = cv2.erode(x, np.ones((2, 2), np.uint8))
    x = _warp(cv2.GaussianBlur(x, (0, 0), 0.8), 40, random.uniform(-0.12, 0.12))
    ys, xs = np.where(x > 0.3)
    if ys.size == 0:
        return to_canvas(gray)
    x = x[max(0, ys.min() - 2): ys.max() + 3, max(0, xs.min() - 6): xs.max() + 7]
    out = _capture(x, random.random() < 0.25)
    return to_canvas(gray) if out is None else out


def render(text: str, font_path: str, neighbours: list[str], old_print: float = 0.35, clean: bool = False) -> np.ndarray:
    """clean=True: undamaged (validation-style) line, still cut and scaled like inference."""
    size = random.randint(44, 76)
    tracking = random.uniform(0.03, 0.38) if random.random() < 0.45 else 0.0
    space = random.uniform(0.8, 3.0) if " " in text and random.random() < 0.5 else 1.0
    if clean:
        g = 255 - _draw(text, font_path, size, tracking, space)
        return to_canvas(cv2.copyMakeBorder(g, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255))
    x = _draw(text, font_path, size, tracking, space)
    if x.shape[1] > 5200:  # very long line: smaller letters, same shape
        size = max(24, int(size * 5200 / x.shape[1]))
        x = _draw(text, font_path, size, tracking, space)
    old = random.random() < old_print
    slant = random.uniform(0.05, 0.34) if old and random.random() < 0.6 else random.uniform(-0.08, 0.16) if random.random() < 0.35 else 0.0
    line_h = x.shape[0]

    # neighbouring lines of the page, cut off by the crop like a real line segment
    top_room = bottom_room = 0
    if neighbours and random.random() < 0.45:
        gap = lambda: random.randint(int(-0.10 * line_h), int(0.25 * line_h))
        parts = {}
        for side in ("top", "bottom"):
            if random.random() < 0.75:
                parts[side] = (_draw(random.choice(neighbours), font_path, size, tracking, space), gap())
        top_room = int(line_h * random.uniform(0.04, 0.16))
        bottom_room = int(line_h * random.uniform(0.04, 0.16))
        page = np.zeros((line_h + top_room + bottom_room, x.shape[1]), np.uint8)
        page[top_room: top_room + line_h] = x
        for side, (n, g) in parts.items():
            shift = random.randint(-n.shape[1] // 3, max(1, x.shape[1] - n.shape[1] // 2))
            y = top_room - g - n.shape[0] if side == "top" else top_room + line_h + g
            for sy0, sy1, dy in [(max(0, -y), min(n.shape[0], page.shape[0] - y), max(0, y))]:
                sx0, dx = max(0, -shift), max(0, shift)
                width = min(n.shape[1] - sx0, page.shape[1] - dx)
                if sy1 > sy0 and width > 0:
                    region = page[dy: dy + sy1 - sy0, dx: dx + width]
                    np.maximum(region, n[sy0:sy1, sx0: sx0 + width], out=region)
        x = page
    tight = top_room > 0
    rough = _rough_ink(x, size)
    if not 0.55 < float((rough > 0.5).sum()) / max(1, int((x > 127).sum())) < 1.5:
        rough = x.astype(np.float32) / 255
    x = _warp(rough, size, slant)
    ys, xs = np.where(x > 0.3)
    if ys.size == 0:
        return render(text, font_path, neighbours, old_print, clean=True)
    m = random.randint(0, 3) if tight else random.randint(2, int(0.35 * size))
    y0, y1 = max(0, ys.min() - m), min(x.shape[0], ys.max() + 1 + m)
    x0, x1 = max(0, xs.min() - random.randint(2, size)), min(x.shape[1], xs.max() + random.randint(2, size))
    x = x[y0:y1, x0:x1]

    out = _capture(x, old)
    return render(text, font_path, neighbours, old_print, clean=True) if out is None else out
