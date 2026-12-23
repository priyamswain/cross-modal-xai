"""Extracts 10 interpretable features from a chest X-ray (224x224 greyscale, uint8)."""
import base64

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

# Approximate lung zones on a centred 224x224 chest X-ray (rows, cols)
LEFT_LUNG = (slice(40, 190), slice(30, 100))     # image left = patient's right lung
RIGHT_LUNG = (slice(40, 190), slice(124, 194))   # image right = patient's left lung
UPPER = slice(40, 110)
LOWER = slice(110, 190)


def _png(img):
    return base64.b64encode(cv2.imencode(".png", cv2.resize(img, (448, 448)))[1]).decode()


def extract(gray):
    g = gray.astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    p = hist / hist.sum()
    edges = cv2.Canny(gray, 50, 150)

    lungs = np.concatenate([clahe[LEFT_LUNG].ravel(), clahe[RIGHT_LUNG].ravel()])
    left, right = g[LEFT_LUNG].mean(), g[RIGHT_LUNG].mean()
    lung_cols = np.concatenate([g[UPPER, 30:100], g[UPPER, 124:194]], axis=1)
    lung_cols_low = np.concatenate([g[LOWER, 30:100], g[LOWER, 124:194]], axis=1)

    q = (gray // 8).astype(np.uint8)                         # 32 grey levels for texture
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 2], levels=32, symmetric=True, normed=True)

    feats = [
        ("Mean brightness", g.mean(), "", 0, 255,
         "Overall whiteness. Fluid or infection makes lungs look whiter."),
        ("Contrast", g.std(), "", 0, 100,
         "How different dark and bright areas are (standard deviation)."),
        ("Histogram entropy", -(p[p > 0] * np.log2(p[p > 0])).sum(), "bits", 0, 5,
         "How spread out the grey levels are; higher means more varied detail."),
        ("Edge density", (edges > 0).mean() * 100, "%", 0, 30,
         "Share of pixels on edges: ribs, borders and lung texture."),
        ("Sharpness", cv2.Laplacian(gray, cv2.CV_64F).var(), "", 0, 2000,
         "Laplacian variance. Low values suggest a blurry image."),
        ("Left–right lung balance", left / (right + 1e-6), "ratio", 0.5, 1.5,
         "1.0 means both lung zones are equally bright; far from 1 can mean one side is denser."),
        ("Upper–lower lung balance", lung_cols.mean() / (lung_cols_low.mean() + 1e-6), "ratio", 0.5, 1.5,
         "Compares upper and lower lung zones; pneumonia often affects one zone more."),
        ("Lung-zone opacity", (lungs > 170).mean() * 100, "%", 0, 60,
         "Share of the lung zones that look white after contrast enhancement; pneumonia adds white patches."),
        ("Texture homogeneity", graycoprops(glcm, "homogeneity").mean(), "", 0, 1,
         "GLCM homogeneity: how smooth and uniform the texture is."),
        ("Texture contrast", graycoprops(glcm, "contrast").mean(), "", 0, 20,
         "GLCM contrast: how sharply neighbouring pixels differ; patchy lungs score higher."),
    ]
    out = []
    for name, v, unit, lo, hi, meaning in feats:
        v = float(v)
        out.append({"name": name, "value": round(v, 3 if abs(v) < 10 else 1), "unit": unit,
                    "position": float(np.clip((v - lo) / (hi - lo), 0, 1)), "meaning": meaning})

    zones = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for (rs, cs), col in ((LEFT_LUNG, (178, 196, 46)), (RIGHT_LUNG, (40, 140, 242))):
        cv2.rectangle(zones, (cs.start, rs.start), (cs.stop, rs.stop), col, 2)
    cv2.line(zones, (20, 110), (204, 110), (255, 255, 255), 1)
    return {"features": out, "histogram": [round(float(v), 4) for v in p],
            "edges_png": _png(edges), "clahe_png": _png(clahe), "zones_png": _png(zones)}
