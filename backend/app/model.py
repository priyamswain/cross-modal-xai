"""
Model loading and preprocessing.

Design choice for a GPU-less 2015 MacBook Air: we do NOT train a model from
scratch. Training even a small CNN on IU X-Ray from zero would take hours on
this CPU. Instead we load torchxrayvision's pretrained DenseNet121
("densenet121-res224-all"), which already ships trained weights for 18
chest-X-ray pathologies across several public datasets (NIH ChestX-ray14,
PadChest, CheXpert, MIMIC-CXR, etc). We only ever run inference and
Grad-CAM/MC-Dropout on top of it — no backprop into the weights, no
optimizer, no dataloader of thousands of images.

This is also why the project doesn't need the full MIMIC-CXR or even
IU X-Ray training set to *run*: those datasets matter only if you later
want to fine-tune the model yourself (see README "Optional: fine-tuning").
"""

import io
import threading

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from . import config

torch.set_num_threads(config.TORCH_THREADS)

_model_lock = threading.Lock()
_model = None
_pathologies = None


def _enable_mc_dropout(model: nn.Module) -> None:
    """Keep Dropout layers active at inference time (the MC-Dropout trick).

    Normally model.eval() freezes dropout. For uncertainty estimation we
    want dropout active, but we still want BatchNorm running in eval mode
    (using its running statistics) rather than batch statistics from a
    batch of size 1. So we eval() the whole model, then flip just the
    Dropout submodules back to train() mode.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def get_model():
    """Lazily load the pretrained model once per process (thread-safe)."""
    global _model, _pathologies
    if _model is not None:
        return _model, _pathologies

    with _model_lock:
        if _model is not None:
            return _model, _pathologies

        import torchxrayvision as xrv  # imported lazily: heavy import

        model = xrv.models.DenseNet(weights=config.MODEL_WEIGHTS)
        _enable_mc_dropout(model)
        _model = model
        _pathologies = list(model.pathologies)
        return _model, _pathologies


def preprocess_image(file_bytes: bytes) -> torch.Tensor:
    """Turn an uploaded image file into the (1, 1, H, W) tensor the model
    expects: single-channel, normalized to roughly [-1024, 1024] the way
    torchxrayvision's pretrained weights were trained, resized/cropped to
    IMG_SIZE x IMG_SIZE.
    """
    import torchxrayvision as xrv
    import torchvision.transforms as T

    img = Image.open(io.BytesIO(file_bytes)).convert("L")  # grayscale
    arr = np.array(img).astype(np.float32)

    # xrv.datasets.normalize expects the raw 0-255 range and maps it to the
    # [-1024, 1024]-ish scale the pretrained weights were trained on.
    arr = xrv.datasets.normalize(arr, 255)
    arr = arr[None, ...]  # (1, H, W) channel-first

    transform = T.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(config.IMG_SIZE),
    ])
    arr = transform(arr)

    tensor = torch.from_numpy(arr).float().unsqueeze(0)  # (1, 1, H, W)
    return tensor


def tensor_to_display_array(tensor: torch.Tensor) -> np.ndarray:
    """Convert the preprocessed model-input tensor back into a 0-255
    uint8 grayscale array, purely for overlaying the Grad-CAM heatmap
    on something the user recognizes as "their X-ray"."""
    arr = tensor.squeeze().detach().cpu().numpy()
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()
    return (arr * 255).astype(np.uint8)
