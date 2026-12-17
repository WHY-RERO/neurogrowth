from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZES = {"1:1": (1080, 1080), "4:5": (1080, 1350), "9:16": (1080, 1920)}
INK = (11, 18, 32)
ACCENT = (34, 211, 238)
ACCENT_2 = (167, 139, 250)
WHITE = (241, 245, 249)
MUTED = (148, 163, 184)
FONT_DIR = Path(r"C:\Windows\Fonts")
FONTS = {"bold": ["segoeuib.ttf", "arialbd.ttf"], "regular": ["segoeui.ttf", "arial.ttf"],
         "mono": ["consola.ttf", "cour.ttf"]}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for name in FONTS[kind]:
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            test = f"{cur} {w}".strip()
            if draw.textlength(test, font=fnt) <= max_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def procedural_background(w: int, h: int, seed: int, style: str = "cyber_neon") -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.array(INK, dtype=np.float32)
    tint = np.array(ACCENT if style != "blueprint" else (59, 130, 246), dtype=np.float32)
    glow = np.exp(-(((xx - w * rng.uniform(.2, .8)) ** 2 + (yy - h * rng.uniform(.1, .5)) ** 2) / (2 * (0.45 * w) ** 2)))
    arr = base + glow[..., None] * tint * 0.22
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")
    step = 60
    for x in range(0, w, step):
        d.line([(x, 0), (x, h)], fill=(*tint.astype(int), 14))
    for y in range(0, h, step):
        d.line([(0, y), (w, y)], fill=(*tint.astype(int), 14))
    pts = rng.uniform([0, 0], [w, h], size=(38, 2))
    for i, p in enumerate(pts):
        dist = np.linalg.norm(pts - p, axis=1)
        for j in np.argsort(dist)[1:3]:
            d.line([tuple(p), tuple(pts[j])], fill=(*ACCENT_2, 60), width=2)
    for p in pts:
        r = rng.uniform(3, 7)
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(*ACCENT, 170))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def cover_crop(img: Image.Image, w: int, h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(w / src_w, h / src_h)
    img = img.resize((math.ceil(src_w * scale), math.ceil(src_h * scale)), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def _shade(img: Image.Image, top: float = 0.25, bottom: float = 0.92) -> Image.Image:
    w, h = img.size
    alpha = np.linspace(top, bottom, h)[:, None] * np.ones((1, w))
    over = Image.new("RGB", (w, h), INK)
    mask = Image.fromarray((alpha * 255).astype(np.uint8), "L")
    return Image.composite(over, img.convert("RGB"), mask)


def _brand(d: ImageDraw.ImageDraw, w: int, h: int, handle: str) -> None:
    f = font("bold", 30)
    d.rounded_rectangle([60, h - 110, 60 + d.textlength(handle, font=f) + 40, h - 58], 26, fill=(*ACCENT, 40),
                        outline=ACCENT, width=2)
    d.text((80, h - 104), handle, font=f, fill=WHITE)


def cover(bg: Image.Image, title: str, subtitle: str, size: str = "9:16", handle: str = "@neurogrowth") -> Image.Image:
    w, h = SIZES[size]
    img = _shade(cover_crop(bg, w, h), 0.15, 0.95)
    d = ImageDraw.Draw(img, "RGBA")
    ft, fs = font("bold", 96 if size == "9:16" else 84), font("regular", 46)
    lines = wrap(d, title, ft, w - 140)[:5]
    y = int(h * (0.42 if size == "9:16" else 0.36))
    d.rectangle([70, y - 34, 190, y - 24], fill=ACCENT)
    for ln in lines:
        d.text((70, y), ln, font=ft, fill=WHITE)
        y += int(ft.size * 1.12)
    y += 20
    for ln in wrap(d, subtitle, fs, w - 140)[:3]:
        d.text((70, y), ln, font=fs, fill=MUTED)
        y += int(fs.size * 1.3)
    _brand(d, w, h, handle)
    return img


def slide(bg: Image.Image, heading: str, points: Iterable[str], index: int, total: int, size: str = "4:5",
          handle: str = "@neurogrowth") -> Image.Image:
    w, h = SIZES[size]
    img = _shade(cover_crop(bg, w, h), 0.55, 0.9)
    d = ImageDraw.Draw(img, "RGBA")
    fh, fb, fn = font("bold", 68), font("regular", 42), font("bold", 30)
    d.text((70, 70), f"{index}/{total}", font=fn, fill=ACCENT)
    y = 140
    for ln in wrap(d, heading, fh, w - 140)[:4]:
        d.text((70, y), ln, font=fh, fill=WHITE)
        y += int(fh.size * 1.15)
    y += 30
    for i, pt in enumerate(points, 1):
        d.ellipse([70, y + 12, 98, y + 40], fill=ACCENT)
        d.text((76, y + 9), str(i), font=font("bold", 22), fill=INK)
        for ln in wrap(d, pt, fb, w - 200)[:4]:
            d.text((120, y), ln, font=fb, fill=WHITE)
            y += int(fb.size * 1.3)
        y += 22
        if y > h - 220:
            break
    _brand(d, w, h, handle)
    return img


def terminal_frames(lines: list[str], size: str = "9:16", fps: int = 30, chars_per_s: float = 18,
                    hold_s: float = 1.2, title: str = "terminal", duration_s: float | None = None) -> Iterable[Image.Image]:
    if duration_s:
        typing_s = max(duration_s - hold_s, 0.5)
        chars_per_s = max(chars_per_s, sum(len(ln) for ln in lines) / typing_s)
        hold_s = duration_s - sum(len(ln) for ln in lines) / chars_per_s
    w, h = SIZES[size]
    fm, ft = font("mono", 40), font("bold", 30)
    base = procedural_background(w, h, seed=7, style="blueprint")
    x0, y0, x1, y1 = 60, int(h * 0.22), w - 60, int(h * 0.78)
    full = []
    for ln in lines:
        full.append(ln)
    per_char = fps / chars_per_s
    total_chars = sum(len(ln) for ln in full)
    n_frames = int(total_chars * per_char + hold_s * fps)
    for f in range(n_frames):
        shown = int(f / per_char)
        img = base.copy()
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle([x0, y0, x1, y1], 24, fill=(5, 10, 20, 235), outline=(*ACCENT, 90), width=2)
        for i, c in enumerate([(248, 113, 113), (250, 204, 21), (74, 222, 128)]):
            d.ellipse([x0 + 30 + i * 36, y0 + 26, x0 + 54 + i * 36, y0 + 50], fill=c)
        d.text((x0 + 150, y0 + 22), title, font=ft, fill=MUTED)
        y, left = y0 + 90, shown
        for ln in full:
            if left <= 0:
                break
            part = ln[:left]
            left -= len(ln)
            color = MUTED if ln.lstrip().startswith("#") else (134, 239, 172)
            prompt = "" if ln.lstrip().startswith("#") else "$ "
            for wl in wrap(d, prompt + part, fm, x1 - x0 - 80):
                d.text((x0 + 40, y), wl, font=fm, fill=color)
                y += 56
        if (f // 15) % 2 == 0:
            d.rectangle([x0 + 40, y + 8, x0 + 62, y + 48], fill=(134, 239, 172))
        yield img
