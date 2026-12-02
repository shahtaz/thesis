
from pathlib import Path
import csv
import math
import random
import time

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.ops import box_iou
from PIL import Image, ImageOps


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "merged_dataset"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"

EPOCHS = 70
BATCH_SIZE = 2
NUM_WORKERS = 2

LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

NUM_CLASSES = 5  # 4 object classes + background

CLASS_NAMES = {
    1: "cattle",
    2: "caterpillar",
    3: "grasshopper",
    4: "locust",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DATASET
# ============================================================

class YoloDetectionDataset(Dataset):

    def __init__(self, split, augment=False):

        self.image_dir = DATASET / "images" / split
        self.label_dir = DATASET / "labels" / split
        self.augment = augment

        if not self.image_dir.exists():
            raise FileNotFoundError(self.image_dir)

        if not self.label_dir.exists():
            raise FileNotFoundError(self.label_dir)

        self.image_map = {}

        for image_path in self.image_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                self.image_map.setdefault(image_path.stem, []).append(image_path)

        self.samples = []

        for label_path in sorted(self.label_dir.glob("*.txt")):

            candidates = self.image_map.get(label_path.stem)

            if not candidates:
                raise FileNotFoundError(
                    f"No image found for label: {label_path}"
                )

            candidates.sort(
                key=lambda p: IMAGE_EXTENSIONS.index(p.suffix.lower())
            )

            self.samples.append((candidates[0], label_path))

        if not self.samples:
            raise RuntimeError(f"No samples found in split: {split}")

        self.color_jitter = transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.05,
        )

        print(f"{split}: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def read_labels(self, label_path, width, height):

        boxes = []
        labels = []

        with open(label_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                parts = line.strip().split()

                if not parts:
                    continue

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid annotation in {label_path}, "
                        f"line {line_number}: {line.strip()}"
                    )

                class_id, cx, cy, bw, bh = map(float, parts)

                class_id = int(class_id)

                if class_id not in range(4):
                    raise ValueError(
                        f"Unexpected class ID {class_id} in {label_path}"
                    )

                x1 = (cx - bw / 2) * width
                y1 = (cy - bh / 2) * height
                x2 = (cx + bw / 2) * width
                y2 = (cy + bh / 2) * height

                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])

                # Torchvision reserves class 0 for background.
                labels.append(class_id + 1)

        return boxes, labels

    def random_crop(self, image, boxes, labels):

        width, height = image.size

        if not boxes or random.random() > 0.25:
            return image, boxes, labels

        # Keep at least 80% of the original image dimensions.
        crop_width = random.randint(
            max(1, int(width * 0.80)), width
        )
        crop_height = random.randint(
            max(1, int(height * 0.80)), height
        )

        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)

        right = left + crop_width
        bottom = top + crop_height

        cropped_boxes = []
        cropped_labels = []

        for box, label in zip(boxes, labels):

            x1, y1, x2, y2 = box

            original_area = max(0, x2 - x1) * max(0, y2 - y1)

            nx1 = max(x1, left)
            ny1 = max(y1, top)
            nx2 = min(x2, right)
            ny2 = min(y2, bottom)

            new_width = nx2 - nx1
            new_height = ny2 - ny1

            if new_width < 2 or new_height < 2:
                continue

            remaining_area = new_width * new_height

            # Avoid retaining boxes that were mostly cropped away.
            if remaining_area < original_area * 0.50:
                continue

            cropped_boxes.append([
                nx1 - left,
                ny1 - top,
                nx2 - left,
                ny2 - top,
            ])

            cropped_labels.append(label)

        image = image.crop((left, top, right, bottom))

        return image, cropped_boxes, cropped_labels

    def __getitem__(self, index):

        image_path, label_path = self.samples[index]

        # Correct image orientation using EXIF metadata.
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")

        width, height = image.size

        boxes, labels = self.read_labels(
            label_path, width, height
        )

        if self.augment:

            # Random horizontal flip with matching box adjustment.
            if random.random() < 0.50:

                image = ImageOps.mirror(image)

                flipped_boxes = []

                for x1, y1, x2, y2 in boxes:
                    flipped_boxes.append([
                        width - x2,
                        y1,
                        width - x1,
                        y2,
                    ])

                boxes = flipped_boxes

            # Random crop with corresponding box adjustment.
            image, boxes, labels = self.random_crop(
                image, boxes, labels
            )

            # Color augmentation does not change box coordinates.
            image = self.color_jitter(image)

        image = transforms.functional.to_tensor(image)

        boxes = torch.as_tensor(
            boxes, dtype=torch.float32
        ).reshape(-1, 4)

        labels = torch.as_tensor(
            labels, dtype=torch.int64
        )

        target = {
            "boxes": boxes,
            "labels": labels,
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# MODEL
# ============================================================

def create_model():

    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    )

    channels = [
        model.head.classification_head.module_list[i][0][0].in_channels
        for i in range(6)
    ]

    anchors = model.anchor_generator.num_anchors_per_location()

    model.head.classification_head = SSDLiteClassificationHead(
        channels,
        anchors,
        NUM_CLASSES,
        nn.BatchNorm2d,
    )

    return model


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_ap(tp, fp, total_gt):

    if total_gt == 0:
        return None

    tp = torch.tensor(tp, dtype=torch.float64)
    fp = torch.tensor(fp, dtype=torch.float64)

    cumulative_tp = torch.cumsum(tp, dim=0)
    cumulative_fp = torch.cumsum(fp, dim=0)

    recall = cumulative_tp / total_gt
    precision = cumulative_tp / (
        cumulative_tp + cumulative_fp + 1e-12
    )

    # COCO-style 101-point interpolated AP.
    ap = 0.0

    for recall_level in torch.linspace(0, 1, 101):

        valid = precision[recall >= recall_level]

        if len(valid) > 0:
            ap += valid.max().item()
        else:
            ap += 0.0

    return ap / 101


def calculate_detection_metrics(all_predictions, all_targets):

    thresholds = [
        0.50, 0.55, 0.60, 0.65, 0.70,
        0.75, 0.80, 0.85, 0.90, 0.95,
    ]

    class_ap = {class_id: [] for class_id in CLASS_NAMES}

    for class_id in CLASS_NAMES:

        class_gt = {}
        detections = []

        for image_index, target in enumerate(all_targets):

            mask = target["labels"] == class_id
            class_gt[image_index] = target["boxes"][mask]

        for image_index, prediction in enumerate(all_predictions):

            mask = prediction["labels"] == class_id

            boxes = prediction["boxes"][mask]
            scores = prediction["scores"][mask]

            for box, score in zip(boxes, scores):

                detections.append((
                    score.item(),
                    image_index,
                    box,
                ))

        detections.sort(key=lambda item: item[0], reverse=True)

        total_gt = sum(len(boxes) for boxes in class_gt.values())

        if total_gt == 0:
            continue

        for threshold in thresholds:

            matched = {
                image_index: set()
                for image_index in class_gt
            }

            tp = []
            fp = []

            for _, image_index, detection_box in detections:

                ground_truth = class_gt[image_index]

                if len(ground_truth) == 0:
                    tp.append(0)
                    fp.append(1)
                    continue

                ious = box_iou(
                    detection_box.unsqueeze(0),
                    ground_truth,
                )[0]

                best_iou, best_index = ious.max(dim=0)
                best_index = best_index.item()

                if (
                    best_iou.item() >= threshold
                    and best_index not in matched[image_index]
                ):

                    tp.append(1)
                    fp.append(0)
                    matched[image_index].add(best_index)

                else:

                    tp.append(0)
                    fp.append(1)

            ap = calculate_ap(tp, fp, total_gt)
            class_ap[class_id].append(ap)

    per_class = {}

    for class_id, values in class_ap.items():

        per_class[CLASS_NAMES[class_id]] = (
            sum(values) / len(values) if values else float("nan")
        )

    all_aps = [
        value
        for values in class_ap.values()
        for value in values
    ]

    map_50_values = [
        values[0]
        for values in class_ap.values()
        if values
    ]

    map_50 = (
        sum(map_50_values) / len(map_50_values)
        if map_50_values else 0.0
    )

    map_50_95 = (
        sum(all_aps) / len(all_aps)
        if all_aps else 0.0
    )

    return map_50, map_50_95, per_class


# ============================================================
# VALIDATION LOSS
# ============================================================

def calculate_validation_loss(model, loader):

    model.train()

    # Keep BatchNorm running statistics fixed during validation.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for images, targets in loader:

            images = [
                image.to(DEVICE, non_blocking=True)
                for image in images
            ]

            targets = [
                {
                    key: value.to(DEVICE, non_blocking=True)
                    for key, value in target.items()
                }
                for target in targets
            ]

            with torch.amp.autocast(
                device_type="cuda",
                enabled=USE_AMP,
            ):

                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            total_loss += loss.item()
            batches += 1

    return total_loss / max(batches, 1)


# ============================================================
# mAP EVALUATION
# ============================================================

def evaluate_map(model, loader):

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for images, targets in loader:

            images = [
                image.to(DEVICE, non_blocking=True)
                for image in images
            ]

            with torch.amp.autocast(
                device_type="cuda",
                enabled=USE_AMP,
            ):

                predictions = model(images)

            for prediction in predictions:

                # Keep the highest-scoring 100 detections per image.
                if len(prediction["scores"]) > 100:

                    indices = torch.topk(
                        prediction["scores"], 100
                    ).indices

                    prediction = {
                        key: value[indices]
                        for key, value in prediction.items()
                    }

                all_predictions.append({
                    key: value.detach().cpu()
                    for key, value in prediction.items()
                })

            for target in targets:

                all_targets.append({
                    key: value.detach().cpu()
                    for key, value in target.items()
                })

    return calculate_detection_metrics(
        all_predictions,
        all_targets,
    )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SSDLite320-MobileNetV3-Large Training")
    print("=" * 65)

    print("Device:", DEVICE)
    print("CUDA enabled:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Dataset:", DATASET)
    print("Output:", OUTPUT_DIR)

    # Datasets
    train_dataset = YoloDetectionDataset(
        "train", augment=True
    )

    valid_dataset = YoloDetectionDataset(
        "valid", augment=False
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        persistent_workers=NUM_WORKERS > 0,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        persistent_workers=NUM_WORKERS > 0,
        collate_fn=collate_fn,
    )

    # Model
    model = create_model().to(DEVICE)

    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    # Smooth learning-rate reduction across all 70 epochs.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=0.00001,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP,
    )

    best_map = -1.0

    history_path = OUTPUT_DIR / "training_history.csv"

    with open(
        history_path, "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "epoch",
            "train_loss",
            "validation_loss",
            "learning_rate",
            "mAP50",
            "mAP50_95",
            "AP_cattle",
            "AP_caterpillar",
            "AP_grasshopper",
            "AP_locust",
            "epoch_minutes",
        ])

        for epoch in range(EPOCHS):

            epoch_start = time.time()

            model.train()

            running_loss = 0.0
            batches = 0

            current_lr = optimizer.param_groups[0]["lr"]

            print("\n" + "=" * 65)
            print(f"Epoch {epoch + 1}/{EPOCHS}")
            print(f"Learning rate: {current_lr:.8f}")
            print("=" * 65)

            for step, (images, targets) in enumerate(train_loader):

                images = [
                    image.to(DEVICE, non_blocking=True)
                    for image in images
                ]

                targets = [
                    {
                        key: value.to(DEVICE, non_blocking=True)
                        for key, value in target.items()
                    }
                    for target in targets
                ]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=USE_AMP,
                ):

                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss at epoch "
                        f"{epoch + 1}, batch {step + 1}: {loss.item()}"
                    )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += loss.item()
                batches += 1

                if (step + 1) % 100 == 0 or (step + 1) == len(train_loader):

                    print(
                        f"Batch {step + 1}/{len(train_loader)} "
                        f"| Loss: {loss.item():.4f}"
                    )

            train_loss = running_loss / max(batches, 1)

            print("\nCalculating validation loss...")

            validation_loss = calculate_validation_loss(
                model, valid_loader
            )

            print("Calculating detection metrics...")

            map_50, map_50_95, per_class = evaluate_map(
                model, valid_loader
            )

            scheduler.step()

            epoch_minutes = (time.time() - epoch_start) / 60

            print("\nEpoch results")
            print("-" * 45)
            print(f"Training loss:       {train_loss:.4f}")
            print(f"Validation loss:     {validation_loss:.4f}")
            print(f"mAP@0.50:            {map_50:.4f}")
            print(f"mAP@0.50:0.95:       {map_50_95:.4f}")

            print("\nPer-class AP (IoU 0.50:0.95):")

            for class_name, ap in per_class.items():
                print(f"{class_name:15s}: {ap:.4f}")

            print(f"\nEpoch duration: {epoch_minutes:.2f} minutes")

            writer.writerow([
                epoch + 1,
                train_loss,
                validation_loss,
                current_lr,
                map_50,
                map_50_95,
                per_class["cattle"],
                per_class["caterpillar"],
                per_class["grasshopper"],
                per_class["locust"],
                epoch_minutes,
            ])

            csv_file.flush()

            # Always save the latest checkpoint.
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_map": best_map,
                    "map_50": map_50,
                    "map_50_95": map_50_95,
                    "class_names": CLASS_NAMES,
                },
                OUTPUT_DIR / "last_model.pth",
            )

            # Select the best model using validation mAP@0.50:0.95.
            if map_50_95 > best_map:

                best_map = map_50_95

                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "map_50": map_50,
                        "map_50_95": map_50_95,
                        "class_ap": per_class,
                        "class_names": CLASS_NAMES,
                    },
                    OUTPUT_DIR / "best_model.pth",
                )

                print("\nNew best model saved!")

            print(f"Best mAP@0.50:0.95 so far: {best_map:.4f}")

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Best model:", OUTPUT_DIR / "best_model.pth")
    print("Last model:", OUTPUT_DIR / "last_model.pth")
    print("History:", history_path)
    print(f"Best validation mAP@0.50:0.95: {best_map:.4f}")


if __name__ == "__main__":
    main()
