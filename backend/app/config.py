"""
Central configuration. Every default here is picked to keep the app usable
on a dual-core, no-GPU 2015 MacBook Air (i5, likely 4-8GB RAM):

- IMG_SIZE 224: the standard size torchxrayvision's pretrained DenseNet121
  expects. Going smaller saves nothing (model is fixed-size); going larger
  only burns RAM/CPU for no accuracy gain here.
- MC_DROPOUT_PASSES 10: 10 forward passes of a ~7M-parameter CNN on a single
  224x224 image takes a couple of seconds on this hardware. The literature
  commonly uses 20-50; 10 is a reasonable trade-off for a responsive demo.
  Raise it later on faster hardware without changing any other code.
- BATCH_SIZE is implicitly 1 everywhere: we only ever process one uploaded
  image at a time. Do not add batching unless you've also added a GPU.
- torch.set_num_threads is capped in model.py to avoid the 2-core CPU
  thrashing on oversubscribed BLAS thread pools.
"""

import os

IMG_SIZE = 224
MC_DROPOUT_PASSES = int(os.environ.get("MC_DROPOUT_PASSES", 10))
UNCERTAINTY_HIGH_THRESHOLD = 0.15  # predictive entropy above this -> "defer to radiologist"
TORCH_THREADS = int(os.environ.get("TORCH_THREADS", 2))  # matches a dual-core i5

# Report generation mode:
#   "template" (default) - rule-based sentence construction from the top
#       predicted pathologies + Grad-CAM region. Near-instant, no extra
#       model to load, ~0 extra RAM. Recommended for this machine.
#   "distilgpt2" - loads DistilGPT-2 (~330MB in fp32) and generates a short
#       free-text report. Works on this laptop but is noticeably slower
#       (a few seconds per report) and uses more RAM. Opt-in only.
REPORT_MODE = os.environ.get("REPORT_MODE", "template")

MODEL_WEIGHTS = os.environ.get("XRV_WEIGHTS", "densenet121-res224-all")

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "null",  # allows opening frontend/index.html directly via file://
]
