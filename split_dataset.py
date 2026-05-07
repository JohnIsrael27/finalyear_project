import os
import random
import shutil
from pathlib import Path

# ---------------- CONFIG ----------------
SOURCE_DIR = "DFU/Patches"
DEST_DIR = "dataset"

SPLIT_RATIO = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")
random.seed(42)
# ----------------------------------------


def create_dirs():
    for split in SPLIT_RATIO:
        for cls in ["normal", "abnormal"]:
            os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)


def split_class(class_name):
    src_path = os.path.join(SOURCE_DIR, class_name)
    images = [f for f in os.listdir(src_path) if f.lower().endswith(VALID_EXTENSIONS)]
    random.shuffle(images)

    total = len(images)
    train_end = int(SPLIT_RATIO["train"] * total)
    val_end = train_end + int(SPLIT_RATIO["val"] * total)

    split_sets = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in split_sets.items():
        for file in files:
            src_file = os.path.join(src_path, file)
            dst_file = os.path.join(DEST_DIR, split, class_name.lower(), file)
            shutil.copy2(src_file, dst_file)

    print(f"{class_name}: {total} images split successfully")


if __name__ == "__main__":
    create_dirs()
    split_class("Normal")
    split_class("Abnormal")
    print("\nDataset splitting completed ✅")
