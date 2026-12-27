"""Grad-CAM for the DR regression model.

The model outputs ONE number (severity score 0-4). Grad-CAM here highlights the
image regions whose features push that score UP, i.e. the regions that made the
model think "more severe".
"""
import cv2
import numpy as np
import torch


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._h = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "gradients", g.detach()))

    def remove(self):
        self._h.remove()

    def __call__(self, x):
        """x: (1,3,H,W) tensor. Returns (score: float, cam: HxW float32 in [0,1])."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.model(x)  # shape (1,)
            score = out[0]
            score.backward()
        acts, grads = self.activations[0], self.gradients[0]  # (C,h,w)
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(0)).cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_CUBIC)
        cam = np.maximum(cam, 0)
        peak = cam.max()
        cam = cam / peak if peak > 1e-8 else np.zeros_like(cam)
        return float(score.detach().item()), cam.astype(np.float32)


def circular_mask(h, w, radius_frac=0.5):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (min(h, w) * radius_frac)
    return np.clip((1.05 - r) / 0.1, 0, 1).astype(np.float32)  # soft edge


def colorize(cam, size):
    """cam (HxW 0-1) -> (RGBA heatmap uint8 at size x size, RGB heatmap uint8)."""
    cam = cv2.resize(cam, (size, size), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, 1)
    rgb = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (np.clip(cam * 1.4, 0, 1) ** 1.2 * 255).astype(np.uint8)
    return np.dstack([rgb, alpha]), rgb


def overlay(base_rgb, cam, strength=0.75):
    """Blend colourised cam on base_rgb (uint8, HxWx3). Low-activation areas stay untouched."""
    h, w = base_rgb.shape[:2]
    rgba, rgb = colorize(cam, max(h, w))
    rgba = cv2.resize(rgba, (w, h))
    a = (rgba[..., 3:4].astype(np.float32) / 255.0) * strength
    out = base_rgb.astype(np.float32) * (1 - a) + rgba[..., :3].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
