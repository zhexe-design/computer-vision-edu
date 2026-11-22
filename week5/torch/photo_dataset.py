"""
WEEK 5 — DAY 3: CUSTOM PYTORCH PHOTO DATASET

Features:
    - Custom Dataset implementation
    - Automatic class discovery
    - Image loading with PIL
    - Optional image transforms
    - Train / validation split
    - Comparison with ImageFolder
"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split

from torchvision import datasets, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PHOTO_DIR = ROOT / "data" / "my_photos"

BATCH_SIZE = 4
VAL_RATIO = 0.2
SEED = 0


# ============================================================
# CUSTOM DATASET
# ============================================================

class PhotoDataset(Dataset):

    def __init__(self, root, transform=None):

        self.root = Path(root)
        self.transform = transform

        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

        # Discover classes
        self.classes = sorted(
            p.name
            for p in self.root.iterdir()
            if p.is_dir()
        )

        if not self.classes:
            raise RuntimeError(
                "No class directories found."
            )

        self.class_to_idx = {
            class_name: idx
            for idx, class_name in enumerate(self.classes)
        }

        # Supported image extensions
        extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp"
        }

        self.samples = []

        for class_name in self.classes:

            class_dir = self.root / class_name

            for image_path in sorted(class_dir.iterdir()):

                if (
                    image_path.is_file()
                    and image_path.suffix.lower() in extensions
                ):

                    label = self.class_to_idx[class_name]

                    self.samples.append(
                        (image_path, label)
                    )

        if not self.samples:
            raise RuntimeError(
                "No supported images found."
            )

        print("PhotoDataset initialized")
        print(f"Classes: {self.classes}")
        print(f"Images: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        image_path, label = self.samples[idx]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("WEEK 5 — DAY 3: PYTORCH CUSTOM DATASET")
    print("=" * 60)

    if not PHOTO_DIR.exists():
        print(
            f"\nDataset directory does not exist: {PHOTO_DIR}"
        )
        print(
            "Create class folders inside data/my_photos/ "
            "and add images to them."
        )
        return

    # --------------------------------------------------------
    # Transforms
    # --------------------------------------------------------

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # --------------------------------------------------------
    # Custom Dataset
    # --------------------------------------------------------

    print("\n[1] Creating custom PhotoDataset...")

    custom_dataset = PhotoDataset(
        PHOTO_DIR,
        transform=transform
    )

    print(f"Total samples: {len(custom_dataset)}")

    print("\nClass mapping:")
    print(custom_dataset.class_to_idx)

    # --------------------------------------------------------
    # Train / validation split
    # --------------------------------------------------------

    print("\n[2] Creating train/validation split...")

    n_val = int(VAL_RATIO * len(custom_dataset))
    n_train = len(custom_dataset) - n_val

    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset = random_split(
        custom_dataset,
        [n_train, n_val],
        generator=generator
    )

    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    print("\n[3] Creating DataLoaders...")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------------
    # Test one batch
    # --------------------------------------------------------

    print("\n[4] Testing training batch...")

    for images, labels in train_loader:

        print(f"Image batch shape: {images.shape}")
        print(f"Label batch shape: {labels.shape}")

        print(f"Labels: {labels}")

        break

    # --------------------------------------------------------
    # Compare with ImageFolder
    # --------------------------------------------------------

    print("\n[5] Comparing with torchvision ImageFolder...")

    image_folder = datasets.ImageFolder(
        root=str(PHOTO_DIR),
        transform=transform
    )

    print(f"Custom Dataset samples: {len(custom_dataset)}")
    print(f"ImageFolder samples:     {len(image_folder)}")

    print("\nCustom classes:")
    print(custom_dataset.classes)

    print("\nImageFolder classes:")
    print(image_folder.classes)

    print("\nCustom class mapping:")
    print(custom_dataset.class_to_idx)

    print("\nImageFolder class mapping:")
    print(image_folder.class_to_idx)

    assert len(custom_dataset) == len(image_folder)

    assert (
        custom_dataset.class_to_idx
        == image_folder.class_to_idx
    )

    print("\nDataset comparison PASSED")

    print("\nDAY 3 DATASET COMPLETED")


if __name__ == "__main__":
    main()