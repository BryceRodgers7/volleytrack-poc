"""
Downloads the "Volleyball Tracker" dataset from Roboflow Universe in YOLOv8
format and writes the dataset path to dataset/dataset_path.txt for use by
train.py.

Dataset: https://universe.roboflow.com/volleyballnft/volleyball-tracker-vvvdx
License: CC BY 4.0
"""

import os
import sys

from dotenv import load_dotenv
from roboflow import Roboflow

WORKSPACE = "volleyballnft"
PROJECT = "volleyball-tracker-vvvdx"
VERSION = 1
DATASET_FORMAT = "yolov8"
DATASET_DIR = "dataset"


def main() -> None:
    load_dotenv()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print(
            "Error: ROBOFLOW_API_KEY is not set.\n"
            "Create a .env file with ROBOFLOW_API_KEY=<your_key> or export it "
            "as an environment variable.\n"
            "Get your key at https://app.roboflow.com → Settings → Roboflow API."
        )
        sys.exit(1)

    print(f"Connecting to Roboflow (workspace: {WORKSPACE}, project: {PROJECT})...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(WORKSPACE).project(PROJECT)

    print(f"Downloading version {VERSION} in {DATASET_FORMAT} format → ./{DATASET_DIR}/")
    dataset = project.version(VERSION).download(
        model_format=DATASET_FORMAT,
        location=DATASET_DIR,
        overwrite=False,
    )

    path_file = os.path.join(DATASET_DIR, "dataset_path.txt")
    with open(path_file, "w") as f:
        f.write(dataset.location)

    print(f"\nDataset saved to: {dataset.location}")
    print(f"Dataset path recorded in: {path_file}")
    print("\nNext step: python train.py")


if __name__ == "__main__":
    main()
