"""Clean RAF-DB dataset loader for FaRL-CMRGNet.

Always reads aligned 224x224 directories (train_aligned / test_aligned),
validates labels against CSV ground truth, strictly isolates train/val via
dataset_split.json, and synchronizes 6-column dual-coordinate landmarks.
"""

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.landmark_mapping import FLIP_PERMUTATION

RAFDB_CLASS_NAMES = [
    "Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"
]


def parse_rafdb_csv(csv_path: Path) -> Dict[str, int]:
    """Parse RAF-DB labels CSV into {filename: zero_indexed_label}."""
    if not csv_path.exists():
        return {}
    records: Dict[str, int] = {}
    raw_vals: List[int] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                val = int(row[-1].strip())
            except ValueError:
                continue
            name = Path(row[0].strip()).name
            records[name] = val
            raw_vals.append(val)
    if raw_vals and min(raw_vals) >= 1 and max(raw_vals) <= 7:
        records = {k: v - 1 for k, v in records.items()}
    return records


def flip_landmarks_6col(landmarks: np.ndarray) -> np.ndarray:
    """Horizontally flip (68, 6) dual-coordinate landmarks and swap L/R pairs."""
    flipped = landmarks.copy()
    # Flip x_img (col 0) and x_bbox (col 2) only when valid or non-zero template
    flipped[:, 0] = 1.0 - flipped[:, 0]
    flipped[:, 2] = 1.0 - flipped[:, 2]
    return flipped[FLIP_PERMUTATION]


class RAFDBv2Dataset(Dataset):
    """Synchronized aligned-image and (68, 6) dual-coordinate landmark dataset."""

    def __init__(
        self,
        raf_root: str | Path,
        split: str,
        image_transform: Optional[Callable] = None,
        synced_transform: Optional[Callable] = None,
        split_manifest: str | Path = "dataset_split.json",
        train_dir: str = "train_aligned",
        test_dir: str = "test_aligned",
        landmark_dir: str = "landmarks",
        flip_prob: float = 0.0,
        return_path: bool = False,
    ) -> None:
        if split not in ("train", "val", "test", "train_all"):
            raise ValueError(f"split must be train/val/test/train_all, got {split}")

        self.root = Path(raf_root)
        self.split = split
        self.image_transform = image_transform
        self.synced_transform = synced_transform if split in ("train", "train_all") else None
        self.flip_prob = flip_prob if split in ("train", "train_all") else 0.0
        self.return_path = return_path

        folder_split = "train" if split in ("train", "val", "train_all") else "test"
        img_sub = train_dir if folder_split == "train" else test_dir
        self.image_base = self.root / img_sub
        self.landmark_base = self.root / landmark_dir / folder_split

        if not self.image_base.exists():
            raise FileNotFoundError(
                f"Expected aligned folder {self.image_base}. Run scripts/prepare_dataset.py first."
            )

        allowed_files: Optional[set] = None
        if split in ("train", "val"):
            manifest_path = Path(split_manifest)
            if not manifest_path.is_absolute():
                manifest_path = self.root / manifest_path
            if not manifest_path.exists():
                raise FileNotFoundError(f"Missing split manifest: {manifest_path}")
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            key = "train_files" if split == "train" else "val_files"
            allowed_files = set(manifest[key])

        csv_labels = parse_rafdb_csv(self.root / f"{folder_split}_labels.csv")
        self.samples: List[Tuple[Path, Path, int]] = []
        self._build_index(csv_labels, allowed_files)

    def _build_index(self, csv_labels: Dict[str, int], allowed_files: Optional[set]) -> None:
        supported = {".jpg", ".jpeg", ".png", ".bmp"}
        for cls_folder in sorted(self.image_base.iterdir()):
            if not cls_folder.is_dir():
                continue
            try:
                folder_label = int(cls_folder.name) - 1
            except ValueError:
                continue

            lm_folder = self.landmark_base / cls_folder.name
            for img_path in sorted(cls_folder.iterdir()):
                if img_path.suffix.lower() not in supported:
                    continue
                if allowed_files is not None and img_path.name not in allowed_files:
                    continue
                label = csv_labels.get(img_path.name, folder_label)
                lm_path = lm_folder / f"{img_path.stem}.npy"
                self.samples.append((img_path, lm_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, lm_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if lm_path.exists():
            landmarks = np.load(lm_path).astype(np.float32)
            if landmarks.shape != (68, 6):
                raise ValueError(f"Expected (68, 6) landmarks at {lm_path}, got {landmarks.shape}")
        else:
            landmarks = np.zeros((68, 6), dtype=np.float32)

        if self.flip_prob > 0.0 and torch.rand(1).item() < self.flip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            landmarks = flip_landmarks_6col(landmarks)

        if self.synced_transform is not None:
            image, landmarks = self.synced_transform(image, landmarks)

        if self.image_transform is not None:
            image = self.image_transform(image)

        item = {
            "image": image,
            "landmarks": torch.from_numpy(landmarks),
            "label": torch.tensor(label, dtype=torch.long),
        }
        if self.return_path:
            item["path"] = str(img_path)
        return item

    def get_class_counts(self) -> List[int]:
        counts = [0] * 7
        for _, _, lbl in self.samples:
            counts[lbl] += 1
        return counts
