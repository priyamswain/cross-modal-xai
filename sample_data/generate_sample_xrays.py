"""
Generates a handful of synthetic, procedurally-drawn chest-X-ray-*like*
grayscale images, purely so you can smoke-test the whole pipeline (upload
-> classify -> Grad-CAM -> uncertainty -> report) before you've downloaded
any real dataset.

These are NOT real medical images and are NOT meant to validate model
accuracy - they're just plausible-looking grayscale inputs of the right
shape so you can confirm the backend runs end-to-end on your machine. For
real evaluation, download the IU Chest X-Ray dataset (see README.md) and
point the frontend at those images instead.

Usage:
    python generate_sample_xrays.py
Writes 3 PNGs into this same folder.
"""

import os

import numpy as np
from PIL import Image, ImageFilter


def make_one(seed: int, artifact: bool) -> Image.Image:
    rng = np.random.default_rng(seed)
    w = h = 512
    base = rng.normal(0.42, 0.05, (h, w))

    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, h / 2

    oval = np.exp(-(((xx - cx) / (w * 0.34)) ** 2 + ((yy - cy) / (h * 0.42)) ** 2))
    base = base * 0.55 + oval * 0.5

    for i in range(9):
        ry = 0.42 * h * (i / 9) + 0.12 * h
        band = np.exp(-(((xx - cx) / (w * 0.40)) ** 2 + ((yy - ry) / (h * 0.018)) ** 2)) * 0.10
        base += band

    spine = np.exp(-(((xx - cx) / (w * 0.024)) ** 2)) * 0.18
    base += spine

    for sx in (-1, 1):
        lx = cx + sx * (w * 0.18)
        lung = np.exp(-(((xx - lx) / (w * 0.17)) ** 2 + ((yy - cy - h * 0.02) / (h * 0.26)) ** 2)) * -0.16
        base += lung

    if artifact:
        hx, hy = cx - w * 0.18, cy - h * 0.15
        blob = np.exp(-(((xx - hx) / (w * 0.06)) ** 2 + ((yy - hy) / (h * 0.06)) ** 2)) * 0.35
        base += blob

    base = np.clip(base, 0, 1)
    img = Image.fromarray((base * 255).astype(np.uint8), mode="L")
    img = img.filter(ImageFilter.GaussianBlur(1.1))
    return img


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    make_one(seed=1, artifact=False).save(os.path.join(out_dir, "sample_normal.png"))
    make_one(seed=2, artifact=True).save(os.path.join(out_dir, "sample_with_artifact.png"))
    make_one(seed=3, artifact=True).save(os.path.join(out_dir, "sample_with_artifact_2.png"))
    print(f"Wrote 3 sample images to {out_dir}")
