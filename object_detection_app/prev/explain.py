"""
Explainability helpers.

Both functions return an RGB uint8 image (H x W x 3) so the UI can show
them with the same code path.

- gradcam_overlay : object-specific Grad-CAM heatmap for ONE detection
- shap_image      : bar chart of why XGBoost chose a class for one detection
"""

import math

import cv2
import numpy as np
import torch
import xgboost as xgb
from torchvision.ops import box_iou
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


FEATURE_NAMES = [
    "is_cattle",
    "is_caterpillar",
    "is_grasshopper",
    "is_locust",
    "score",
    "center_x",
    "center_y",
    "width",
    "height",
    "area",
]


# ============================================================
# OBJECT-SPECIFIC GRAD-CAM
# ============================================================

def gradcam_overlay(
    activation,
    gradient,
    frame_bgr,
    region=None,
    box=None,
    mask_to_box=True,
):
    """
    activation : 1 x C x H x W  feature map of the target layer
    gradient   : 1 x C x H x W  d(detection score) / d(activation)
    frame_bgr  : original frame (BGR, uint8)
    region     : (y0, y1, x0, x1) fractions of the feature map that hold
                 real image content (the rest is padding). None = all.
    box        : (x1, y1, x2, y2) of the explained detection, in frame pixels
    mask_to_box: zero the heat outside the box and re-normalise inside it

    Returns an RGB uint8 overlay.
    """

    A = activation[0].float()
    G = gradient[0].float()

    # Grad-CAM: channel weights = spatially averaged gradients
    weights = G.mean(dim=(1, 2), keepdim=True)

    cam = torch.relu((weights * A).sum(dim=0)).cpu().numpy()

    H, W = cam.shape

    # Drop padded area so the map lines up with the image
    if region is not None:

        y0, y1, x0, x1 = region

        r0 = int(round(H * y0))
        r1 = max(r0 + 1, int(round(H * y1)))
        c0 = int(round(W * x0))
        c1 = max(c0 + 1, int(round(W * x1)))

        cam = cam[r0:r1, c0:c1]

    cam = cam / (cam.max() + 1e-8)

    h, w = frame_bgr.shape[:2]

    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    if box is not None:

        x1, y1, x2, y2 = [int(round(v)) for v in box]

        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        if mask_to_box and x2 > x1 and y2 > y1:

            masked = np.zeros_like(cam)

            masked[y1:y2, x1:x2] = cam[y1:y2, x1:x2]

            cam = masked / (masked.max() + 1e-8)

    heat = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    # Blend per pixel: no heat -> original image shows through
    alpha = (0.65 * cam)[..., None]

    overlay = (
        frame_bgr.astype(np.float32) * (1 - alpha)
        + heat.astype(np.float32) * alpha
    ).astype(np.uint8)

    if box is not None:

        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


# ============================================================
# GRADIENT EXTRACTION (one function per architecture family)
#
# Each returns (activation, gradient, region) for ONE detection, or
# None if there is nothing to explain. The target layer is chosen so
# that it is UPSTREAM of every detection head, otherwise detections
# made by a different pyramid level would get a zero gradient.
# ============================================================

def cam_torchvision(model, is_frcnn, frame_bgr, box, device):
    """Faster R-CNN (layer3 of ResNet) and SSDLite (first feature block)."""

    if is_frcnn:
        layer = model.backbone.body.layer3
    else:
        layer = model.backbone.features[0]

    store = {}

    handle = layer.register_forward_hook(
        lambda module, inputs, output: store.__setitem__("act", output)
    )

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    tensor = (
        torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
    )

    h, w = frame_bgr.shape[:2]

    try:

        with torch.enable_grad():

            result = model([tensor])[0]

            if len(result["scores"]) == 0:
                return None

            target_box = torch.tensor(
                [[float(v) for v in box]],
                dtype=result["boxes"].dtype,
                device=result["boxes"].device,
            )

            # Pick the output detection that matches the box we explain
            index = int(
                torch.argmax(
                    box_iou(result["boxes"].detach(), target_box)[:, 0]
                )
            )

            grad = torch.autograd.grad(
                result["scores"][index],
                store["act"],
                allow_unused=True,
            )[0]

    finally:

        handle.remove()

    if grad is None:
        return None

    if is_frcnn:

        # Faster R-CNN resizes then pads to a multiple of 32
        t = model.transform

        scale = min(t.min_size[-1] / min(h, w), t.max_size / max(h, w))

        new_h, new_w = int(h * scale), int(w * scale)

        pad_h = math.ceil(new_h / 32) * 32
        pad_w = math.ceil(new_w / 32) * 32

        region = (0.0, new_h / pad_h, 0.0, new_w / pad_w)

    else:

        # SSDLite stretches to 320x320, no padding
        region = None

    return store["act"].detach(), grad.detach(), region


def cam_yolo(net, imgsz, frame_bgr, box, cls_id, device):
    """
    Ultralytics YOLO (v8 / v11). `net` must be an UNFUSED DetectionModel
    that predict() has never touched (predict() creates inference-mode
    tensors that autograd cannot use).
    The target layer is the P3 neck output (Detect.f[0]), which feeds
    all three detection scales.
    """

    layer = net.model[net.model[-1].f[0]]

    store = {}

    handle = layer.register_forward_hook(
        lambda module, inputs, output: store.__setitem__("act", output)
    )

    # Letterbox to a square canvas, remembering the mapping
    size = int(math.ceil(imgsz / 32) * 32)

    h, w = frame_bgr.shape[:2]

    r = min(size / h, size / w)

    new_h, new_w = int(round(h * r)), int(round(w * r))

    top, left = (size - new_h) // 2, (size - new_w) // 2

    canvas = np.full((size, size, 3), 114, dtype=np.uint8)

    canvas[top:top + new_h, left:left + new_w] = cv2.resize(
        frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )

    rgb = np.ascontiguousarray(canvas[..., ::-1])

    tensor = (
        torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255.0)
        .to(device)
    )

    tensor.requires_grad_(True)

    try:

        with torch.enable_grad():

            out = net(tensor)

            pred = out[0] if isinstance(out, (list, tuple)) else out

            p = pred[0]                                  # (4 + nc, anchors)

            cx, cy, bw, bh = p[0], p[1], p[2], p[3]

            anchor_boxes = torch.stack(
                [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1
            )

            target_box = torch.tensor(
                [[
                    box[0] * r + left,
                    box[1] * r + top,
                    box[2] * r + left,
                    box[3] * r + top,
                ]],
                dtype=p.dtype,
                device=p.device,
            )

            iou = box_iou(anchor_boxes.detach(), target_box)[:, 0]

            class_scores = p[4 + int(cls_id)]

            index = int(torch.argmax(class_scores.detach() * iou))

            grad = torch.autograd.grad(
                class_scores[index],
                store["act"],
                allow_unused=True,
            )[0]

    finally:

        handle.remove()

    if grad is None:
        return None

    region = (
        top / size,
        (top + new_h) / size,
        left / size,
        (left + new_w) / size,
    )

    return store["act"].detach(), grad.detach(), region


# ============================================================
# SHAP FOR THE XGBOOST REFINER (native, no extra dependency)
# ============================================================

def shap_image(classifier, row, class_id, title="", top_k=10):
    """
    classifier : fitted XGBClassifier
    row        : 1 x 10 float32 array (one detection)
    class_id   : class whose contributions are plotted
    Returns an RGB uint8 bar chart.
    """

    booster = classifier.get_booster()

    contrib = booster.predict(
        xgb.DMatrix(row),
        pred_contribs=True,
        validate_features=False,
    )

    # Multiclass output: n x classes x (features + 1)
    if contrib.ndim == 3:
        contrib = contrib[:, int(class_id), :]

    values = contrib[0, :-1]                     # last column = bias

    order = np.argsort(np.abs(values))[::-1][:top_k][::-1]

    # Figure + Agg canvas (not pyplot) so it is safe in a QThread
    fig = Figure(figsize=(4, 3), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ax.barh(
        [f"{FEATURE_NAMES[i]} = {row[0, i]:.2f}" for i in order],
        values[order],
        color=["#d62728" if v > 0 else "#1f77b4" for v in values[order]],
    )

    ax.axvline(0, color="gray", lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("SHAP contribution (log-odds)", fontsize=8)
    ax.tick_params(labelsize=7)

    fig.tight_layout()
    canvas.draw()

    return np.asarray(canvas.buffer_rgba())[..., :3].copy()