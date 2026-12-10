from typing import Dict, List

from pydantic import BaseModel


class PathologyScore(BaseModel):
    label: str
    probability: float
    uncertainty_std: float


class AnalyzeResponse(BaseModel):
    pathologies: List[PathologyScore]
    predictive_entropy: float
    high_uncertainty: bool
    region_description: str
    report_text: str
    heatmap_overlay_png_base64: str
    mc_dropout_passes: int


class HealthResponse(BaseModel):
    status: str
    report_mode: str
    mc_dropout_passes: int
    device: str
