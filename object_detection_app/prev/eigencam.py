"""
EigenCAM helper (gradient-free) for Ultralytics YOLO models.

eigencam_overlay : heatmap of the dominant activation pattern of a layer
yolo_region      : which part of the feature map is real image (not padding)
"""

import math

import cv2
import numpy as np
import torch


def yolo_region(height, width, imgsz):
    """
    Ultralytics letterboxes a single image to the smallest rectangle whose
    sides are multiples of 32, with the padding split evenly on both sides.
    Returns (y0, y1, x0, x1) as fractions of the feature map that hold the
    real image.
    """

    r = min(imgsz / height, imgsz / width)

    new_h, new_w = int(round(height * r)), int(round(width * r))

    pad_h = int(math.ceil(new_h / 32) * 32)
    pad_w = int(math.ceil(new_w / 32) * 32)

    top = (pad_h - new_h) / 2
    left = (pad_w - new_w) / 2

    return (
        top / pad_h,
        (top + new_h) / pad_h,
        left / pad_w,
        (left + new_w) / pad_w,
    )


def eigencam_overlay(activation, frame_bgr, region=None):
    """
    activation : 1 x C x H x W tensor captured by a forward hook
    frame_bgr  : original frame (BGR, uint8)
    region     : (y0, y1, x0, x1) fractions to keep (removes padding)
    Returns an RGB uint8 overlay.
    """

    with torch.no_grad():

        a = activation[0].float()                # C x H x W

        C, H, W = a.shape

        A = a.reshape(C, -1).T                   # HW x C

        A = A - A.mean(0, keepdim=True)

        # First principal component of the activations
        _, _, Vt = torch.linalg.svd(A, full_matrices=False)

        cam = (A @ Vt[0]).reshape(H, W)

        # The sign of a principal component is arbitrary. Choose the sign
        # that agrees with overall activation strength, so "hot" = "active".
        energy = a.abs().mean(0)

        corr = torch.corrcoef(
            torch.stack([cam.flatten(), energy.flatten()])
        )[0, 1]

        if torch.isfinite(corr) and corr < 0:
            cam = -cam

        cam = cam.cpu().numpy()

    # Remove the padded border so the map lines up with the image
    if region is not None:

        y0, y1, x0, x1 = region

        r0 = int(round(H * y0))
        r1 = max(r0 + 1, int(round(H * y1)))
        c0 = int(round(W * x0))
        c1 = max(c0 + 1, int(round(W * x1)))

        cam = cam[r0:r1, c0:c1]

    cam = np.clip(cam, 0, None)

    cam = cam / (cam.max() + 1e-8)

    h, w = frame_bgr.shape[:2]

    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    heat = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    # Per-pixel blend: where there is no heat, the original image shows
    alpha = (0.6 * cam)[..., None]

    overlay = (
        frame_bgr.astype(np.float32) * (1 - alpha)
        + heat.astype(np.float32) * alpha
    ).astype(np.uint8)

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)