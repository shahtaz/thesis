"""
Grad-CAM helper for torchvision detectors (Faster R-CNN, SSDLite320).

Usage inside the model manager:

    cam = DetectionGradCAM(target_layer, model.transform)

    cam.enabled = True
    with torch.enable_grad():
        result = model([tensor])[0]          # normal eval-mode forward
    cam.enabled = False

    kept = result["scores"][keep_mask]       # scores that are actually drawn
    overlay_rgb = cam.explain(kept, frame_bgr)

Grad-CAM here explains the SUM of the kept detection scores: which regions
of the target feature map pushed the detector towards the boxes it drew.
"""

import cv2
import numpy as np
import torch


class DetectionGradCAM:

    def __init__(self, layer, transform):
        """
        layer     : module whose output (1 x C x H x W) is the feature map
        transform : model.transform (GeneralizedRCNNTransform), used to find
                    which part of the feature map is real image vs padding
        """

        self.enabled = False
        self.activation = None
        self.valid_fraction = (1.0, 1.0)

        self._handles = [
            layer.register_forward_hook(self._save_activation),
            transform.register_forward_hook(self._save_valid_region),
        ]

    # --------------------------------------------------------

    def _save_activation(self, module, inputs, output):

        # Only keep the graph when an explanation was requested,
        # otherwise normal inference would hold on to memory.
        if self.enabled:
            self.activation = output

    def _save_valid_region(self, module, inputs, output):

        if not self.enabled:
            return

        image_list = output[0]

        padded_h, padded_w = image_list.tensors.shape[-2:]
        img_h, img_w = image_list.image_sizes[0]

        self.valid_fraction = (img_h / padded_h, img_w / padded_w)

    def remove(self):

        for handle in self._handles:
            handle.remove()

        self._handles.clear()
        self.activation = None

    # --------------------------------------------------------

    def explain(self, scores, frame_bgr):
        """
        scores    : 1-D tensor of detection scores that still carry autograd
                    history (taken from the model output, NOT detached)
        frame_bgr : original frame (BGR uint8)
        Returns an RGB uint8 overlay, or None if nothing can be explained.
        """

        activation = self.activation
        self.activation = None

        if (
            activation is None
            or scores.numel() == 0
            or not scores.requires_grad
        ):
            return None

        grads = torch.autograd.grad(
            scores.sum(),
            activation,
            allow_unused=True,
        )[0]

        if grads is None:
            return None

        with torch.no_grad():

            # Channel weights = spatial mean of the gradients
            weights = grads[0].mean(dim=(1, 2), keepdim=True)

            cam = torch.relu((weights * activation[0]).sum(0))

            cam = cam.cpu().numpy()

        return _overlay(cam, frame_bgr, self.valid_fraction)


# ------------------------------------------------------------

def _overlay(cam, frame_bgr, valid_fraction):

    H, W = cam.shape

    # Drop the zero-padding (bottom/right for Faster R-CNN)
    fy, fx = valid_fraction

    rows = max(1, int(round(H * fy)))
    cols = max(1, int(round(W * fx)))

    cam = cam[:rows, :cols]

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    h, w = frame_bgr.shape[:2]

    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    heat = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    alpha = (0.6 * cam)[..., None]

    overlay = (
        frame_bgr.astype(np.float32) * (1 - alpha)
        + heat.astype(np.float32) * alpha
    ).astype(np.uint8)

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)