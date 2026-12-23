"""Shared code: loading X-rays, the dataset, the improved model and metrics.

Used by evaluate.py, finetune.py, calibrate.py and predictor.py.
"""
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from torch.utils.data import Dataset

CLASSES = ["NORMAL", "PNEUMONIA"]          # folder names in the Kaggle dataset; label 0 and 1
PRETRAINED = "densenet121-res224-all"      # torchxrayvision weights already used in the app

_crop = xrv.datasets.XRayCenterCrop()
_resize = xrv.datasets.XRayResizer(224, engine="cv2")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_xray(path):
    """Read an image file and return a [1, 224, 224] tensor in torchxrayvision's range."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    img = xrv.datasets.normalize(img.astype(np.float32), 255)   # -> [-1024, 1024]
    img = _resize(_crop(img[None, ...]))
    return torch.from_numpy(img).float()


def list_images(root):
    """Return [(path, label)] from root/NORMAL and root/PNEUMONIA."""
    items = []
    for label, cls in enumerate(CLASSES):
        for ext in ("*.jpeg", "*.jpg", "*.png"):
            items += [(p, label) for p in glob.glob(os.path.join(root, cls, ext))]
    if not items:
        raise SystemExit(f"No images found under {root}/NORMAL or {root}/PNEUMONIA")
    return sorted(items)


class XrayFolder(Dataset):
    def __init__(self, items, augment=None):
        self.items, self.augment = items, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        x = load_xray(path)
        if self.augment is not None:
            x = self.augment(x)
        return x, torch.tensor(label, dtype=torch.float32)


class PneumoniaNet(nn.Module):
    """DenseNet121 pretrained on chest X-rays + a new pneumonia head.

    The head has dropout, so Monte Carlo Dropout really works: the backbone runs
    once and only the small head is repeated, which is fast on a CPU.
    """

    def __init__(self, p_drop=0.3, pretrained=True):
        super().__init__()
        base = xrv.models.DenseNet(weights=PRETRAINED if pretrained else None)
        self.features = base.features          # ends with norm5: the last conv feature map
        self.p_drop = p_drop
        self.head = nn.Linear(1024, 1)

    def embed(self, x):
        f = F.relu(self.features(x))
        return F.adaptive_avg_pool2d(f, 1).flatten(1)            # [B, 1024]

    def forward(self, x):
        f = F.dropout(self.embed(x), self.p_drop, training=self.training)
        return self.head(f).squeeze(1)                           # logit, [B]

    @torch.no_grad()
    def mc_predict(self, x, passes=10, temperature=1.0):
        """Monte Carlo Dropout: mean probability and binary entropy over `passes`."""
        f = self.embed(x)
        logits = torch.stack([self.head(F.dropout(f, self.p_drop, training=True)).squeeze(1)
                              for _ in range(passes)])           # [passes, B]
        probs = torch.sigmoid(logits / temperature)
        mean = probs.mean(0)
        return mean, binary_entropy(mean), probs.std(0)


def load_finetuned(weights_path, device=None):
    device = device or get_device()
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model = PneumoniaNet(p_drop=ckpt.get("p_drop", 0.3), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def binary_entropy(p, eps=1e-7):
    """Uncertainty of a yes/no prediction in nats: 0 = certain, 0.693 = coin flip."""
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def expected_calibration_error(probs, labels, bins=10):
    """ECE: average gap between confidence and accuracy (0 = perfectly calibrated)."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf = np.where(probs >= 0.5, probs, 1 - probs)
    correct = ((probs >= 0.5) == (labels == 1)).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)
