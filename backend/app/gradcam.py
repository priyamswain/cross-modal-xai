"""
Grad-CAM, implemented directly with PyTorch forward/backward hooks.

We deliberately did NOT pull in Captum for this. Captum is a fine library,
but for a single-technique use case it is extra install weight (and extra
transitive dependencies) for a laptop where every pip install counts. A
~40-line hook-based Grad-CAM is easy to audit, easy to explain in a viva,
and has no additional runtime cost beyond one extra backward pass.

The implementation is written against "the last convolutional feature map
of the network" rather than a hardcoded torchxrayvision attribute name, so
it keeps working even if the installed torchxrayvision/torchvision version
renames internal submodules.
"""

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _find_last_conv_layer(model: torch.nn.Module) -> torch.nn.Module:
    last_conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in model; cannot run Grad-CAM.")
    return last_conv


class GradCAM:
    """Usage:
        cam = GradCAM(model)
        heatmap, logits = cam.run(input_tensor, target_index)
    `heatmap` is a (H, W) float array in [0, 1], same spatial size as the
    input image, ready to overlay.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module = None):
        self.model = model
        self.target_layer = target_layer or _find_last_conv_layer(model)
        self._activations = None
        self._gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        # register_full_backward_hook is the non-deprecated API (PyTorch >= 1.8)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def run(self, input_tensor: torch.Tensor, target_index: int) -> Tuple[np.ndarray, torch.Tensor]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)  # (1, num_pathologies)
        score = logits[:, target_index].sum()
        score.backward(retain_graph=False)

        # Global-average-pool the gradients over H, W -> per-channel weight.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, logits.detach()


def overlay_heatmap(base_gray_uint8: np.ndarray, heatmap01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 0-1 heatmap onto a grayscale uint8 image, returns an RGB uint8 array."""
    import cv2

    base_rgb = cv2.cvtColor(base_gray_uint8, cv2.COLOR_GRAY2RGB)
    heatmap_uint8 = (heatmap01 * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    blended = (base_rgb.astype(np.float32) * (1 - alpha) + heatmap_color.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)
