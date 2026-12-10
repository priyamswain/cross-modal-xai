"""
FastAPI backend entrypoint.

Run with (see README for full setup):
    uvicorn app.main:app --reload --port 8000

Endpoints:
    GET  /api/health   - quick check that the model loaded and settings
    POST /api/analyze  - upload a chest X-ray image, get back:
                            - per-pathology probability + MC-Dropout std
                            - a scalar predictive-entropy uncertainty score
                            - a Grad-CAM heatmap overlaid on the image (PNG, base64)
                            - a short generated report (see app/report.py)

Everything in this file is intentionally synchronous/single-request: there
is no task queue, no background worker, no batching. On a 2-core laptop
with no GPU, trying to serve concurrent heavy requests would just thrash
both requests simultaneously rather than help throughput. If you need to
demo it to several people at once, that's what the "defer to radiologist"
framing already optimizes for - one case at a time, carefully.
"""

import base64
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from . import config, gradcam, model, report, uncertainty
from .schemas import AnalyzeResponse, HealthResponse, PathologyScore

app = FastAPI(
    title="Cross-Modal Explainable AI for Medical Diagnosis",
    description=(
        "Chest X-ray triage demo combining a pretrained vision classifier, "
        "Grad-CAM visual explanations, Monte-Carlo-Dropout uncertainty "
        "quantification, and a generated text report."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB is generous for a single X-ray PNG/JPEG


@app.on_event("startup")
def _warm_up_model():
    # Load the pretrained weights once, at process startup, rather than on
    # the first request - so the first real user doesn't pay the ~1-2s
    # weight-loading cost on top of inference.
    model.get_model()


@app.get("/api/health", response_model=HealthResponse)
def health():
    net, _ = model.get_model()
    return HealthResponse(
        status="ok",
        report_mode=config.REPORT_MODE,
        mc_dropout_passes=config.MC_DROPOUT_PASSES,
        device="cpu",
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(400, f"Unsupported file type: {file.content_type}. Upload a PNG or JPEG.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "File too large (max 10MB).")

    try:
        Image.open(io.BytesIO(raw)).verify()
    except Exception:
        raise HTTPException(400, "Could not read this file as an image.")

    net, pathologies = model.get_model()

    try:
        input_tensor = model.preprocess_image(raw)
    except Exception as exc:
        raise HTTPException(400, f"Could not preprocess image: {exc}")

    # 1) Point-estimate prediction + Grad-CAM on the top predicted class.
    #    (A single extra forward+backward pass; cheap relative to the
    #    MC-Dropout loop below.)
    cam = gradcam.GradCAM(net)
    try:
        with_grad_logits = net(input_tensor)
        top_index = int(with_grad_logits.squeeze(0).argmax().item())
        heatmap, _ = cam.run(input_tensor, top_index)
    finally:
        cam.remove_hooks()

    # 2) MC-Dropout pass for epistemic uncertainty (no grad needed here).
    unc = uncertainty.mc_dropout_predict(net, input_tensor, pathologies)

    # 3) Cross-modal step: numbers + heatmap location -> short text report.
    region = report.describe_region(heatmap)
    report_text = report.generate_report(
        unc.mean_probs, region, unc.high_uncertainty, unc.predictive_entropy
    )

    # 4) Build the overlay image to send back to the frontend.
    base_gray = model.tensor_to_display_array(input_tensor)
    overlay = gradcam.overlay_heatmap(base_gray, heatmap)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    scores = [
        PathologyScore(
            label=label,
            probability=unc.mean_probs[label],
            uncertainty_std=unc.std_probs[label],
        )
        for label in pathologies
    ]
    scores.sort(key=lambda s: s.probability, reverse=True)

    return AnalyzeResponse(
        pathologies=scores,
        predictive_entropy=unc.predictive_entropy,
        high_uncertainty=unc.high_uncertainty,
        region_description=region,
        report_text=report_text,
        heatmap_overlay_png_base64=overlay_b64,
        mc_dropout_passes=config.MC_DROPOUT_PASSES,
    )


# --- Serve the frontend from this same app/process -------------------------
import os
from fastapi.staticfiles import StaticFiles

_frontend_dir = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")
if os.path.isdir(_frontend_dir):
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
