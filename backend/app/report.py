"""
Cross-modal step: turn the vision model's numeric findings + the Grad-CAM
region into a short natural-language radiology-style report.

Two interchangeable backends, selected by config.REPORT_MODE:

  "template" (default, recommended on this laptop)
      Pure Python string templating. Zero extra model, zero extra RAM,
      sub-millisecond. This is intentionally the default for a 2015 Air:
      it keeps the full pipeline (classify -> explain -> quantify
      uncertainty -> report) snappy even with the classifier and Grad-CAM
      already loaded.

  "distilgpt2"
      Loads Hugging Face's DistilGPT-2 (82M params, ~330MB rss) and
      generates a few words of free text conditioned on the structured
      findings. This is the "heavier but more genuinely generative" option
      for when you want to demo true cross-modal text generation (closer
      to the project's literature-review framing of an encoder-decoder
      pipeline) rather than templated text. It still runs fine on this
      machine; expect ~2-5s per report instead of <1ms.

Both paths consume the same structured `findings` dict, so swapping modes
never touches the rest of the backend.
"""

import threading
from typing import Dict, List

from . import config

_gpt2_lock = threading.Lock()
_gpt2_pipeline = None


def describe_region(heatmap01) -> str:
    """Map the Grad-CAM centroid onto a human-readable 3x3 grid location,
    e.g. "upper-left quadrant" -- mirrors how a radiologist would phrase it,
    and is what lets the generated sentence point at the same region the
    heatmap highlights, instead of the two being generated independently."""
    import numpy as np

    h, w = heatmap01.shape
    ys, xs = np.mgrid[0:h, 0:w]
    total = heatmap01.sum()
    if total <= 1e-8:
        return "no clearly localized region"

    cy = float((ys * heatmap01).sum() / total) / h
    cx = float((xs * heatmap01).sum() / total) / w

    vertical = "upper" if cy < 0.4 else ("lower" if cy > 0.6 else "mid")
    horizontal = "left" if cx < 0.4 else ("right" if cx > 0.6 else "central")

    if horizontal == "central" and vertical == "mid":
        return "central region"
    if horizontal == "central":
        return f"{vertical} central region"
    return f"{vertical}-{horizontal} quadrant"


def _top_findings(mean_probs: Dict[str, float], threshold: float = 0.5, max_items: int = 3):
    ranked = sorted(mean_probs.items(), key=lambda kv: kv[1], reverse=True)
    above = [(label, p) for label, p in ranked if p >= threshold]
    return (above or ranked[:1])[:max_items]


def generate_template_report(mean_probs: Dict[str, float], region: str,
                              high_uncertainty: bool, predictive_entropy: float) -> str:
    top = _top_findings(mean_probs)
    if not top:
        return "No pathology reached the reporting threshold; study appears unremarkable."

    findings_text = "; ".join(f"{label} ({p * 100:.0f}% confidence)" for label, p in top)
    region_text = (
        f" Model attention (Grad-CAM) is concentrated in the {region}."
        if region != "no clearly localized region" else ""
    )

    if high_uncertainty:
        tail = (
            f" Epistemic uncertainty is HIGH (predictive entropy {predictive_entropy:.2f}); "
            "this case is flagged for review by a human radiologist rather than "
            "an autonomous call."
        )
    else:
        tail = f" Epistemic uncertainty is low (predictive entropy {predictive_entropy:.2f})."

    return f"Findings suggestive of: {findings_text}.{region_text}{tail}"


def _get_gpt2_pipeline():
    global _gpt2_pipeline
    if _gpt2_pipeline is not None:
        return _gpt2_pipeline
    with _gpt2_lock:
        if _gpt2_pipeline is None:
            from transformers import pipeline
            _gpt2_pipeline = pipeline(
                "text-generation",
                model="distilgpt2",
                device=-1,  # force CPU; this laptop has no usable GPU backend
            )
        return _gpt2_pipeline


def generate_gpt2_report(mean_probs: Dict[str, float], region: str,
                         high_uncertainty: bool, predictive_entropy: float) -> str:
    top = _top_findings(mean_probs)
    findings_text = ", ".join(label for label, _ in top)
    prompt = (
        f"Radiology report. Findings suggestive of {findings_text}, "
        f"localized to the {region}. Impression:"
    )
    generator = _get_gpt2_pipeline()
    out = generator(
        prompt, max_new_tokens=40, do_sample=False, num_return_sequences=1,
        pad_token_id=50256,
    )
    text = out[0]["generated_text"]
    if high_uncertainty:
        text += (
            f" [High epistemic uncertainty, entropy={predictive_entropy:.2f} "
            "- defer to human radiologist.]"
        )
    return text


def generate_report(mean_probs: Dict[str, float], region: str,
                     high_uncertainty: bool, predictive_entropy: float) -> str:
    if config.REPORT_MODE == "distilgpt2":
        return generate_gpt2_report(mean_probs, region, high_uncertainty, predictive_entropy)
    return generate_template_report(mean_probs, region, high_uncertainty, predictive_entropy)
