"""
Fine-tunes YOLOv8n on the volleyball dataset downloaded by download_dataset.py.

Expects dataset/dataset_path.txt to contain the path written by download_dataset.py,
or falls back to dataset/ directly if that file doesn't exist.

Best weights are saved to: runs/detect/volleytrack/weights/best.pt
"""

import argparse
import os
import sys

from ultralytics import YOLO

BASE_MODEL = "yolov8n.pt"
DATASET_PATH_FILE = os.path.join("dataset", "dataset_path.txt")
DEFAULT_EPOCHS = 50
DEFAULT_IMG_SIZE = 640
PROJECT_NAME = "volleytrack"
RUN_NAME = "volleytrack"


def resolve_data_yaml() -> str:
    if os.path.exists(DATASET_PATH_FILE):
        with open(DATASET_PATH_FILE) as f:
            dataset_location = f.read().strip()
    elif os.path.isdir("dataset"):
        dataset_location = "dataset"
    else:
        print(
            "Error: dataset not found.\n"
            "Run 'python download_dataset.py' first."
        )
        sys.exit(1)

    data_yaml = os.path.join(dataset_location, "data.yaml")
    if not os.path.exists(data_yaml):
        print(f"Error: could not find data.yaml at {data_yaml}")
        print("Make sure the dataset downloaded successfully.")
        sys.exit(1)

    return data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on volleyball data")
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Training image size (default: {DEFAULT_IMG_SIZE})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size; -1 = auto-detect based on available memory (default: -1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Training device: 'cpu', '0' (first GPU), '0,1' (multi-GPU), etc. "
             "Defaults to auto-detect.",
    )
    args = parser.parse_args()

    data_yaml = resolve_data_yaml()
    print(f"Using dataset config: {data_yaml}")

    print(f"Loading base model: {BASE_MODEL}")
    model = YOLO(BASE_MODEL)

    print(
        f"\nStarting fine-tuning for {args.epochs} epochs "
        f"(imgsz={args.imgsz}, batch={args.batch})...\n"
    )
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=PROJECT_NAME,
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    weights_path = os.path.join(PROJECT_NAME, RUN_NAME, "weights", "best.pt")
    if os.path.exists(weights_path):
        print(f"\nTraining complete. Best weights saved to: {weights_path}")
        print(f"\nNext step: python track.py --video path/to/match.mp4 --model {weights_path}")
    else:
        print(f"\nTraining complete. Check {PROJECT_NAME}/{RUN_NAME}/ for saved weights.")


if __name__ == "__main__":
    main()
