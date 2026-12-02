"""
YOLOv8n Training Script
Thesis: Cattle and Agricultural Pest Detection

Location:
experiments/YOLOv8/train_yolov8.py

Tuned for: RTX 3050 4GB VRAM, 16GB RAM (Windows-safe settings).
If everything runs fine, raise BATCH_SIZE and WORKERS one step at a time.
"""

from pathlib import Path
import shutil
import sys

import torch
from ultralytics import YOLO


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_YAML = PROJECT_ROOT / "merged_dataset" / "data.yaml"

MODEL_DIR = Path(__file__).resolve().parent

TRAINING_DIR = MODEL_DIR / "training"
WEIGHTS_DIR = MODEL_DIR / "weights"


# ==========================================
# 2. TRAINING CONFIGURATION
# ==========================================

MODEL_NAME = "yolov8n.pt"

EPOCHS = 70
IMAGE_SIZE = 640        # keep 640: pests are small objects
BATCH_SIZE = 4          # safe start. Try 6, then 8 once stable
DEVICE = 0
WORKERS = 2             # safe on Windows. Try 3, then 4 once stable
PATIENCE = 10
SEED = 42

CACHE = "disk"          # "disk" is safe; "ram" is faster but can cause
                        # paging-file errors on Windows with workers > 0;
                        # False disables caching


# ==========================================
# 3. MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("YOLOv8n TRAINING")
    print("=" * 60)

    # ---- GPU check ----
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. PyTorch is CPU-only or the")
        print("driver is missing. Training on CPU would be extremely slow.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB)")

    # ---- Dataset check ----
    if not DATA_YAML.exists():
        print("ERROR: Dataset configuration not found!")
        print(DATA_YAML)
        sys.exit(1)

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Project directory: {PROJECT_ROOT}")
    print(f"Dataset: {DATA_YAML}")
    print(f"Training output: {TRAINING_DIR}")
    print(f"Batch: {BATCH_SIZE} | Workers: {WORKERS} | Cache: {CACHE}")

    print("\nLoading pretrained YOLOv8n model...")
    model = YOLO(MODEL_NAME)

    print("\nStarting training...")

    # ======================================
    # 4. TRAIN MODEL
    # ======================================

    try:
        results = model.train(
            data=str(DATA_YAML),

            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,

            device=DEVICE,
            workers=WORKERS,
            cache=CACHE,

            patience=PATIENCE,
            seed=SEED,
            deterministic=False,   # slightly faster
            amp=True,              # mixed precision (check log for
                                   # "AMP: checks passed")

            project=str(TRAINING_DIR),
            name="yolov8n",

            pretrained=True,
            plots=False,
            save=True,
            verbose=True,
        )

    except torch.cuda.OutOfMemoryError:
        print("\nERROR: CUDA out of memory.")
        print("Lower BATCH_SIZE (e.g. 4 -> 2), close Chrome/other GPU apps,")
        print("and run again.")
        sys.exit(1)

    # ======================================
    # 5. SAVE BEST MODEL
    # ======================================

    run_directory = Path(results.save_dir)

    best_model = run_directory / "weights" / "best.pt"
    last_model = run_directory / "weights" / "last.pt"

    if best_model.exists():
        destination = WEIGHTS_DIR / "yolov8n_best.pt"
        shutil.copy2(best_model, destination)

        print("\nBest model saved successfully!")
        print(destination)
    else:
        print("\nWARNING: best.pt was not found.")

    if last_model.exists():
        print("\nLast checkpoint:")
        print(last_model)

    # ======================================
    # 6. FINISH
    # ======================================

    print("\n" + "=" * 60)
    print("YOLOv8n TRAINING COMPLETED")
    print("=" * 60)

    print(f"Training results: {run_directory}")
    print(f"Model weights: {WEIGHTS_DIR}")


# ==========================================
# 7. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()