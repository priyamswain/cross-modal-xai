"""Cross-Modal Explainable AI v2: FastAPI backend.

Pneumonia: an ensemble of fine-tuned DenseNet121 models (weights/ens_seed*.pt) with test-time
views, a decision threshold chosen on validation data, and an uncertainty flag.
Also: 18-condition screen, Grad-CAM, 10 extracted image features, deep features, a report.

Run from this folder:   uvicorn app:app --port 8002
"""
import base64
import glob
import json
import os
import tempfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from common import PRETRAINED, binary_entropy, get_device, load_finetuned, load_xray
from features import extract

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = get_device()
torch.set_grad_enabled(True)


def _load_json(*parts):
    p = os.path.join(HERE, *parts)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------- models ----------
ENS_PATHS = sorted(glob.glob(os.path.join(HERE, "weights", "ens_seed*.pt")))
SINGLE = os.path.join(HERE, "weights", "pneumonia_densenet.pt")
WEIGHT_PATHS = ENS_PATHS or ([SINGLE] if os.path.exists(SINGLE) else [])
if not WEIGHT_PATHS:
    raise SystemExit("No trained models found. Put ens_seed1.pt, ens_seed2.pt, ens_seed3.pt "
                     "(or pneumonia_densenet.pt) in backend/weights/ - see README.md")
MODELS = [load_finetuned(p, DEVICE) for p in WEIGHT_PATHS]
ENS_METRICS = _load_json("results", "ensemble", "metrics.json")
CAL = _load_json("weights", "calibration.json") or {}

if ENS_PATHS and ENS_METRICS:
    DECISION_T = ENS_METRICS["at_val_threshold"]["threshold"]
    ENTROPY_T = ENS_METRICS.get("entropy_threshold", 0.35)
else:
    DECISION_T = 0.5
    ENTROPY_T = CAL.get("entropy_threshold", 0.35)
MODE = f"Ensemble of {len(MODELS)} fine-tuned DenseNet121 models" if len(MODELS) > 1 else "Single fine-tuned DenseNet121"
MULTI = xrv.models.DenseNet(weights=PRETRAINED).to(DEVICE).eval()
DISEASES = [(i, d) for i, d in enumerate(MULTI.pathologies) if d]

PLAIN = {
    "Atelectasis": "part of a lung collapsed", "Consolidation": "lung tissue filled with fluid or pus",
    "Infiltration": "substance spreading into lung tissue", "Pneumothorax": "air leaked around the lung",
    "Edema": "fluid build-up in the lungs", "Emphysema": "damaged air sacs", "Fibrosis": "scarred lung tissue",
    "Effusion": "fluid around the lungs", "Pneumonia": "lung infection",
    "Pleural_Thickening": "thickened lining around the lungs", "Cardiomegaly": "enlarged heart",
    "Nodule": "small round spot in the lung", "Mass": "larger spot in the lung (over 3 cm)",
    "Hernia": "organ pushing through the diaphragm", "Lung Lesion": "abnormal area in the lung",
    "Fracture": "broken rib or bone", "Lung Opacity": "area whiter (denser) than normal lung",
    "Enlarged Cardiomediastinum": "widened area around the heart",
}

app = FastAPI(title="Cross-Modal Explainable AI v2")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


# ---------- helpers ----------
def square_224(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(img, (224, 224))


def overlay_png(gray, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mixed = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.55, heat, 0.45, 0)
    return base64.b64encode(cv2.imencode(".png", cv2.resize(mixed, (448, 448), interpolation=cv2.INTER_CUBIC))[1]).decode()


def region(cam):
    ys, xs = np.nonzero(cam >= 0.6)
    if len(ys) == 0:
        return "no single region"
    cy, cx = ys.mean() / cam.shape[0], xs.mean() / cam.shape[1]
    v = "upper" if cy < 0.4 else ("lower" if cy > 0.65 else "middle")
    h = "left side of the image" if cx < 0.4 else ("right side of the image" if cx > 0.6 else "central")
    return f"{v} {h}" if h != "central" else f"{v} central region"


def views(x):
    """Same test-time views as ensemble_eval.py: original, 3 small shifts, a small zoom."""
    out = [x] + [torch.roll(x, shifts=(dy, dx), dims=(2, 3)) for dx, dy in ((8, 0), (-8, 0), (0, 8))]
    z = F.interpolate(x, scale_factor=1.06, mode="bilinear", align_corners=False)
    o = (z.shape[-1] - x.shape[-1]) // 2
    return out + [z[..., o:o + x.shape[-2], o:o + x.shape[-1]]]


def cam_for(model, x, index=None):
    store = {}

    def hook(_, __, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = model.features.register_forward_hook(hook)
    model.zero_grad()
    out = model(x)
    (out[0, index] if index is not None else out.sum()).backward()
    h.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def predict_pneumonia(x):
    vs = views(x)
    per_model, mc_spread = [], []
    with torch.no_grad():
        for m in MODELS:
            probs = [torch.sigmoid(m(v)).item() for v in vs]
            per_model.append(float(np.mean(probs)))
            f = m.embed(x)
            mc = torch.stack([torch.sigmoid(m.head(F.dropout(f, m.p_drop, training=True))).squeeze()
                              for _ in range(10)])
            mc_spread.append(float(mc.std()))
    p = float(np.mean(per_model))
    ent = float(binary_entropy(torch.tensor(p)))
    disagree = len({pm >= DECISION_T for pm in per_model}) > 1
    cams = [cam_for(m, x) for m in MODELS]
    return {"probability": p, "decision_threshold": DECISION_T, "positive": p >= DECISION_T,
            "per_model": per_model, "entropy": ent, "entropy_threshold": ENTROPY_T,
            "models_disagree": disagree, "mc_dropout_spread": float(np.mean(mc_spread)),
            "flagged": bool(ent > ENTROPY_T or disagree), "cam": np.mean(cams, axis=0)}


def multi_disease(x, gray):
    with torch.no_grad():
        out = MULTI(x)[0]
    scores = sorted(((d, float(out[i]), i) for i, d in DISEASES), key=lambda t: -t[1])
    res = []
    for k, (d, s, i) in enumerate(scores):
        item = {"name": d.replace("_", " "), "score": s, "above": s >= 0.5, "plain": PLAIN.get(d, "")}
        if k < 3:
            cam = cam_for(MULTI, x, i)
            item["heatmap_png"], item["region"] = overlay_png(gray, cam), region(cam)
        res.append(item)
    return res


def deep_features(x):
    m = MODELS[0]
    with torch.no_grad():
        f = m.embed(x)[0].cpu().numpy()
    contrib = f * m.head.weight[0].detach().cpu().numpy()
    top = np.argsort(-np.abs(contrib))[:10]
    return {"length": int(f.size), "active_percent": round(float((f > 1e-3).mean() * 100), 1),
            "l2_norm": round(float(np.linalg.norm(f)), 2),
            "top": [{"feature": int(i), "contribution": round(float(contrib[i]), 4)} for i in top],
            "preview": [round(float(v), 3) for v in f[:64]]}


def report(pn, reg, conds, feats):
    yes = pn["positive"]
    t = (f"Findings {'suggestive of' if yes else 'not suggestive of'} pneumonia "
         f"(ensemble probability {pn['probability']:.0%}; decision threshold {pn['decision_threshold']:.2f}). "
         f"Model attention (Grad-CAM) is concentrated in the {reg}. ")
    op = next(f for f in feats if f["name"] == "Lung-zone opacity")
    bal = next(f for f in feats if f["name"] == "Left–right lung balance")
    t += f"Lung-zone opacity is {op['value']}% and left–right balance is {bal['value']}. "
    others = [c for c in conds if c["above"] and c["name"] != "Pneumonia"][:4]
    if others:
        t += "The 18-condition screen also flags: " + "; ".join(f"{c['name']} ({c['score']:.0%})" for c in others) + ". "
    if pn["flagged"]:
        why = "the models disagree" if pn["models_disagree"] else "uncertainty is above the validated threshold"
        t += f"This case is flagged for review by a human radiologist because {why}."
    else:
        t += "Uncertainty is below the validated threshold and the models agree."
    return t + " Decision support only, not a diagnosis."


# ---------- routes ----------
@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/info")
def info():
    acc = None
    if ENS_METRICS and ENS_PATHS:
        acc = ENS_METRICS["at_val_threshold"]
    else:
        m = _load_json("results", "finetuned", "metrics.json")
        if m:
            acc = {k: m[k] for k in ("accuracy", "auroc", "sensitivity", "specificity")}
            acc.update({"precision": None, "f1": None, "threshold": 0.5})
    return {"mode": MODE, "models": [os.path.basename(p) for p in WEIGHT_PATHS],
            "decision_threshold": DECISION_T, "entropy_threshold": ENTROPY_T,
            "test_metrics": acc,
            "deferral": (ENS_METRICS or {}).get("at_entropy_threshold") if ENS_PATHS else None,
            "baselines": [{"paper": "Kermany et al. 2018 (Cell)", "accuracy": 0.928, "same_test_set": True},
                          {"paper": "Rajaraman et al. 2018 (Applied Sciences)", "accuracy": 0.962, "same_test_set": None}]}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1].lower() or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
        path = tmp.name
    try:
        try:
            x = load_xray(path)[None].to(DEVICE)
            gray = square_224(path)
        except Exception:
            raise HTTPException(400, "Could not read that file as an image.")
        pn = predict_pneumonia(x)
        cam = pn.pop("cam")
        reg = region(cam)
        conds = multi_disease(x, gray)
        feats = extract(gray)
        return {"pneumonia": pn, "heatmap_png": overlay_png(gray, cam), "region": reg,
                "conditions": conds, "features": feats, "deep": deep_features(x),
                "report": report(pn, reg, conds, feats["features"]), "mode": MODE}
    finally:
        os.remove(path)
