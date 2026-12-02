
import cv2
import numpy as np
import torch


def yolo_region(height, width, imgsz):
    """
    Return the valid image region as fractions of the feature map.
    """
    scale = min(imgsz / height, imgsz / width)

    new_h = round(height * scale)
    new_w = round(width * scale)

    padded_h = int(np.ceil(new_h / 32) * 32)
    padded_w = int(np.ceil(new_w / 32) * 32)

    top = (padded_h - new_h) / 2
    left = (padded_w - new_w) / 2

    return (
        top / padded_h,
        (top + new_h) / padded_h,
        left / padded_w,
        (left + new_w) / padded_w,
    )


def _normalize(cam):
    cam = np.maximum(cam, 0)

    maximum = float(cam.max())

    if maximum <= 1e-8:
        return np.zeros_like(cam, dtype=np.float32)

    return (cam / maximum).astype(np.float32)


def eigencam_overlay(activation, frame_bgr, region=None, boxes=None):
    """
    Detection-focused EigenCAM for YOLO.

    activation: 1 x C x H x W feature tensor
    frame_bgr: original image
    region: valid image region from yolo_region()
    boxes: detected boxes in original-image XYXY coordinates

    Returns RGB uint8 overlay, or None if no valid explanation exists.
    """

    if activation is None or activation.ndim != 4:
        return None

    if boxes is None or len(boxes) == 0:
        return None

    with torch.no_grad():

        features = activation[0].detach().float()

        channels, feature_h, feature_w = features.shape

        if not torch.isfinite(features).all():
            return None

        # Create a spatial mask containing detected objects.
        mask = np.zeros(
            (feature_h, feature_w),
            dtype=np.uint8,
        )

        image_h, image_w = frame_bgr.shape[:2]

        if region is None:
            y0, y1, x0, x1 = 0.0, 1.0, 0.0, 1.0
        else:
            y0, y1, x0, x1 = region

        valid_y0 = int(round(feature_h * y0))
        valid_y1 = int(round(feature_h * y1))
        valid_x0 = int(round(feature_w * x0))
        valid_x1 = int(round(feature_w * x1))

        valid_mask = np.zeros_like(mask)
        valid_mask[
            valid_y0:valid_y1,
            valid_x0:valid_x1
        ] = 1

        # Map original-image boxes into feature-map coordinates.
        for box in boxes:

            x1, y1, x2, y2 = map(float, box)

            x1 = np.clip(x1, 0, image_w)
            x2 = np.clip(x2, 0, image_w)
            y1 = np.clip(y1, 0, image_h)
            y2 = np.clip(y2, 0, image_h)

            if x2 <= x1 or y2 <= y1:
                continue

            fx1 = int(round(x1 / image_w * feature_w))
            fx2 = int(round(x2 / image_w * feature_w))

            fy1 = int(round(y1 / image_h * feature_h))
            fy2 = int(round(y2 / image_h * feature_h))

            fx1 = np.clip(fx1, 0, feature_w - 1)
            fx2 = np.clip(fx2, 0, feature_w)
            fy1 = np.clip(fy1, 0, feature_h - 1)
            fy2 = np.clip(fy2, 0, feature_h)

            mask[fy1:fy2, fx1:fx2] = 1

        mask = mask * valid_mask

        positions = np.flatnonzero(mask.reshape(-1))

        if len(positions) < 2:
            return None

        # Select only spatial feature vectors inside detections.
        matrix = features.reshape(channels, -1).T
        selected = matrix[torch.as_tensor(
            positions,
            device=matrix.device,
        )]

        # Center the selected feature vectors.
        selected = selected - selected.mean(
            dim=0,
            keepdim=True,
        )

        # First principal component.
        try:
            _, _, vh = torch.linalg.svd(
                selected,
                full_matrices=False,
            )
        except RuntimeError:
            return None

        component = vh[0]

        values = selected @ component

        # Resolve the arbitrary PCA sign using activation energy.
        energy = features.abs().mean(dim=0).reshape(-1)
        selected_energy = energy[
            torch.as_tensor(positions, device=energy.device)
        ]

        correlation = torch.corrcoef(
            torch.stack([values, selected_energy])
        )[0, 1]

        if torch.isfinite(correlation) and correlation < 0:
            values = -values

        cam = torch.zeros(
            feature_h * feature_w,
            device=features.device,
            dtype=torch.float32,
        )

        cam[
            torch.as_tensor(positions, device=cam.device)
        ] = values

        cam = cam.reshape(feature_h, feature_w)
        cam = cam.cpu().numpy()

    # Keep heat only inside the detected regions.
    cam = _normalize(cam)
    cam *= mask.astype(np.float32)

    if cam.max() <= 1e-8:
        return None

    height, width = frame_bgr.shape[:2]

    cam = cv2.resize(
        cam,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    heat = cv2.applyColorMap(
        (cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    alpha = (0.55 * cam)[..., None]

    overlay = (
        frame_bgr.astype(np.float32) * (1 - alpha)
        + heat.astype(np.float32) * alpha
    ).clip(0, 255).astype(np.uint8)

    return cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB,
    )
