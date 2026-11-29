"""
Week 6 — Day 1
COLMAP image-capture audit + PyTorch ants-and-bees DataLoader.

Run from any working directory:
    python week6_colmap/day1_colmap_pipeline.py

The script uses paths relative to this file, downloads the PyTorch
Hymenoptera dataset if needed, creates a 4x4 batch grid, and audits
the photos placed in images/ for the COLMAP GUI exercise.
"""

from __future__ import annotations

import csv
import sys
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

try:
    import torch
    from torchvision import datasets, transforms
    from torchvision.utils import make_grid, save_image
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "python -m pip install torch torchvision pillow\n"
        f"\nOriginal error: {exc}"
    )

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"

DATASET_URL = (
    "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
)
ZIP_PATH = DATA_DIR / "hymenoptera_data.zip"
DATASET_DIR = DATA_DIR / "hymenoptera_data"

BATCH_SIZE = 16
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
BAD_OR_UNSUPPORTED_EXTENSIONS = {".heic", ".heif", ".webp"}


def create_project_structure() -> None:
    for folder in (DATA_DIR, DATA_DIR / "object01", RESULTS_DIR, IMAGES_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    experiments_file = BASE_DIR / "experiments.csv"
    if not experiments_file.exists():
        with experiments_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "run", "date", "images_total", "images_registered",
                "points3d", "reproj_px", "t_features_s",
                "t_matching_s", "t_mapping_s", "notes"
            ])

    notes_file = BASE_DIR / "notes.md"
    if not notes_file.exists():
        notes_file.write_text(
            "# Week 6 — Day 1 notes\n\n"
            "## COLMAP reconstruction\n"
            "- Object:\n"
            "- Phone:\n"
            "- Image count:\n"
            "- Registered images:\n"
            "- Feature extraction time (s):\n"
            "- Matching time (s):\n"
            "- Mapping time (s):\n"
            "- 3D points:\n"
            "- Mean reprojection error (px):\n"
            "- Failed images and suspected reasons:\n\n"
            "## Transfer learning\n"
            "1. Why do we normalize with ImageNet mean/std?\n"
            "2. Why do validation images not use random augmentation?\n"
            "3. What is a pretrained network?\n\n"
            "## Reflection\n"
            "- Weakest stage of my photo capture and why:\n",
            encoding="utf-8"
        )


def download_and_extract_dataset() -> None:
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"

    if train_dir.exists() and val_dir.exists():
        print("[OK] Hymenoptera dataset already exists.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists():
        print("[DOWNLOAD] Downloading ants-and-bees dataset...")
        try:
            urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        except Exception as exc:
            raise RuntimeError(
                "Dataset download failed. Check your internet connection "
                f"or download manually from {DATASET_URL}"
            ) from exc

    print("[EXTRACT] Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(DATA_DIR)

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Dataset extracted, but expected train/ and val/ folders "
            f"were not found under: {DATASET_DIR}"
        )

    print("[OK] Dataset downloaded and extracted.")


def build_dataloaders():
    transforms_by_split = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]),
    }

    image_datasets = {
        split: datasets.ImageFolder(
            root=str(DATASET_DIR / split),
            transform=transforms_by_split[split]
        )
        for split in ("train", "val")
    }

    dataloaders = {
        split: torch.utils.data.DataLoader(
            image_datasets[split],
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            num_workers=0,  # reliable on Windows
            pin_memory=torch.cuda.is_available(),
        )
        for split in ("train", "val")
    }

    train_classes = image_datasets["train"].classes
    val_classes = image_datasets["val"].classes
    if train_classes != val_classes:
        raise RuntimeError(
            f"Train/val classes differ: {train_classes} vs {val_classes}"
        )

    print("\n[DATASET]")
    print(f"Classes: {train_classes}")
    print(f"Training images:   {len(image_datasets['train'])}")
    print(f"Validation images: {len(image_datasets['val'])}")
    print(f"Training batches:   {len(dataloaders['train'])}")
    print(f"Validation batches: {len(dataloaders['val'])}")
    print(f"Device available:   {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    return image_datasets, dataloaders


def save_training_batch_grid(dataloaders) -> None:
    images, labels = next(iter(dataloaders["train"]))

    # Undo ImageNet normalization so the saved grid looks like normal photos.
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    display_images = (images * std + mean).clamp(0, 1)

    grid = make_grid(
        display_images,
        nrow=4,
        padding=3,
        normalize=False
    )

    output_path = RESULTS_DIR / "hymenoptera_train_batch_4x4.png"
    save_image(grid, output_path)
    print(f"\n[OK] Saved 4x4 training batch grid: {output_path}")


def audit_colmap_photos() -> None:
    photo_paths = sorted(
        path for path in IMAGES_DIR.iterdir()
        if path.is_file()
    )

    supported = [
        path for path in photo_paths
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    unsupported = [
        path for path in photo_paths
        if path.suffix.lower() in BAD_OR_UNSUPPORTED_EXTENSIONS
    ]
    other = [
        path for path in photo_paths
        if path not in supported and path not in unsupported
    ]

    report_lines = [
        "COLMAP PHOTO CAPTURE AUDIT",
        f"Date: {date.today().isoformat()}",
        f"Images folder: {IMAGES_DIR}",
        f"Total files: {len(photo_paths)}",
        f"Supported image files: {len(supported)}",
        f"HEIC/HEIF/WebP (convert before COLMAP): {len(unsupported)}",
        f"Other files: {len(other)}",
        "",
    ]

    widths = []
    unreadable = []

    for path in supported:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                widths.append(image.size)
                report_lines.append(
                    f"OK | {path.name} | {image.width}x{image.height}"
                )
        except Exception as exc:
            unreadable.append(path.name)
            report_lines.append(f"UNREADABLE | {path.name} | {exc}")

    if widths:
        report_lines.extend([
            "",
            f"Smallest width: {min(size[0] for size in widths)} px",
            f"Smallest height: {min(size[1] for size in widths)} px",
        ])

    if unsupported:
        report_lines.extend(["", "Convert these before COLMAP:"])
        report_lines.extend(f"- {path.name}" for path in unsupported)

    if unreadable:
        report_lines.extend(["", "Files that could not be opened:"])
        report_lines.extend(f"- {name}" for name in unreadable)

    if not supported:
        report_lines.extend([
            "",
            "No supported photos found yet.",
            "Put JPG/JPEG/PNG photos of your object into this images folder."
        ])

    report_path = RESULTS_DIR / "capture_audit.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n[COLMAP PHOTO AUDIT]")
    print(f"Photos folder: {IMAGES_DIR}")
    print(f"Supported photos: {len(supported)}")
    print(f"HEIC/HEIF/WebP: {len(unsupported)}")
    print(f"Unreadable photos: {len(unreadable)}")
    print(f"Report: {report_path}")

    if len(supported) < 50:
        print("[WARNING] Aim for 50–70 sharp, overlapping photos.")
    elif len(supported) > 70:
        print("[NOTE] You have more than the target 50–70 photos.")
    else:
        print("[OK] Photo count is within the target range (50–70).")

    if unsupported:
        print("[WARNING] COLMAP may not read HEIC/HEIF/WebP. Convert to JPG.")


def main() -> None:
    print("=" * 64)
    print("WEEK 6 — DAY 1: COLMAP + TRANSFER LEARNING")
    print("=" * 64)

    create_project_structure()
    audit_colmap_photos()
    download_and_extract_dataset()
    _, dataloaders = build_dataloaders()
    save_training_batch_grid(dataloaders)

    print("\n[DONE]")
    print(f"1. Put/keep COLMAP photos in: {IMAGES_DIR}")
    print(f"2. Open COLMAP and create database: {DATA_DIR / 'object01' / 'database.db'}")
    print(f"3. Use images folder: {IMAGES_DIR}")
    print(f"4. Record reconstruction metrics in: {BASE_DIR / 'experiments.csv'}")
    print(f"5. Review notes template: {BASE_DIR / 'notes.md'}")


if __name__ == "__main__":
    main()
