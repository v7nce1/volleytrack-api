"""
Fine-tune YOLOv8 on volleyball-specific data.

This script downloads the COCO dataset (sports ball class only),
optionally merges in your own labeled footage, and runs YOLOv8 fine-tuning.

Run locally (not on Railway):
    python utils/fine_tune.py

Requirements:
    - ~4GB disk for COCO sports ball subset
    - GPU strongly recommended (CPU works but is slow)
    - ultralytics, fiftyone (pip install fiftyone)

Output:
    runs/train/volleyball/weights/best.pt
    → Copy this to the project root and set MODEL_PATH=best.pt in .env
"""

import os
from pathlib import Path


def download_coco_sports_ball():
    """
    Use FiftyOne to download only the sports ball images from COCO.
    This is ~3x faster than downloading all of COCO.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        print("Install fiftyone first:  pip install fiftyone")
        return None

    print("Downloading COCO sports ball subset (this takes a few minutes)...")

    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections"],
        classes=["sports ball"],
        max_samples=5000,
    )

    # Export in YOLO format
    export_dir = Path("datasets/coco_sports_ball")
    export_dir.mkdir(parents=True, exist_ok=True)

    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        classes=["sports ball"],
    )

    print(f"Dataset exported to {export_dir}")
    return str(export_dir)


def create_dataset_yaml(dataset_dir: str, output_path: str = "volleyball.yaml"):
    """
    Create a YOLO dataset config YAML file.
    """
    yaml_content = f"""# Volleyball detection dataset
path: {os.path.abspath(dataset_dir)}
train: images/train
val:   images/val

# Classes
nc: 1
names:
  0: volleyball
"""
    with open(output_path, "w") as f:
        f.write(yaml_content)

    print(f"Dataset YAML written to {output_path}")
    return output_path


def fine_tune(
    base_model: str = "yolov8n.pt",
    dataset_yaml: str = "volleyball.yaml",
    epochs: int = 50,
    img_size: int = 640,
    batch: int = 16,
):
    """
    Fine-tune YOLOv8 on the volleyball dataset.

    Args:
        base_model: Starting weights — yolov8n.pt (fast) or yolov8s.pt (more accurate)
        dataset_yaml: Path to the dataset YAML
        epochs: Training epochs (50 is a good starting point)
        img_size: Input image size
        batch: Batch size (reduce to 8 if you get OOM errors)
    """
    from ultralytics import YOLO

    print(f"Fine-tuning {base_model} for {epochs} epochs...")
    model = YOLO(base_model)

    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        project="runs/train",
        name="volleyball",
        patience=15,         # Early stopping
        save=True,
        save_period=10,
        val=True,
        plots=True,
        # Augmentation (helps with varied lighting conditions)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    best_weights = Path("runs/train/volleyball/weights/best.pt")
    if best_weights.exists():
        print(f"\n✓ Training complete!")
        print(f"  Best weights: {best_weights}")
        print(f"  mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.3f}")
        print(f"\nNext steps:")
        print(f"  1. Copy {best_weights} to the project root")
        print(f"  2. Set MODEL_PATH=best.pt in your Railway environment variables")
    else:
        print("Training finished but best.pt not found — check runs/train/volleyball/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for volleyball detection")
    parser.add_argument("--model",   default="yolov8n.pt", help="Base model weights")
    parser.add_argument("--epochs",  default=50, type=int,  help="Training epochs")
    parser.add_argument("--batch",   default=16, type=int,  help="Batch size")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--dataset-dir", default="datasets/coco_sports_ball")
    args = parser.parse_args()

    if not args.skip_download:
        dataset_dir = download_coco_sports_ball()
        if dataset_dir is None:
            exit(1)
    else:
        dataset_dir = args.dataset_dir

    yaml_path = create_dataset_yaml(dataset_dir)
    fine_tune(
        base_model=args.model,
        dataset_yaml=yaml_path,
        epochs=args.epochs,
        batch=args.batch,
    )
