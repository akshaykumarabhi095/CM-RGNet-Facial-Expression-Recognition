"""Create deterministic stratified 80/20 train/val split from RAF-DB train set."""

import csv
import json
from collections import Counter
from pathlib import Path
from sklearn.model_selection import train_test_split


def _parse_train_labels(csv_path: Path):
    """Read RAF-DB train_labels.csv -> list of (image_name, zero_indexed_label)."""
    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                raw_lbl = int(row[1].strip())
            except ValueError:
                continue  # header row
            records.append((row[0].strip(), raw_lbl))

    labels = [r[1] for r in records]
    if min(labels) == 1 and max(labels) == 7:
        records = [(img, lbl - 1) for img, lbl in records]
    return records


def main(raf_root: Path | None = None, seed: int = 42) -> None:
    root = raf_root or (Path(__file__).resolve().parent.parent / "raf_db")
    csv_path = root / "train_labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    records = _parse_train_labels(csv_path)
    filenames = [r[0] for r in records]
    labels = [r[1] for r in records]

    # Verify zero overlap risk and actual image presence
    missing = 0
    for img_name, lbl in records:
        folder_idx = lbl + 1
        if not (root / "train" / str(folder_idx) / img_name).exists():
            missing += 1
    if missing:
        raise RuntimeError(f"Found {missing} CSV rows missing in {root / 'train'}")

    train_idx, val_idx = train_test_split(
        range(len(filenames)),
        test_size=0.20,
        stratify=labels,
        random_state=seed,
    )

    train_files = [filenames[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_files = [filenames[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    train_counts = dict(sorted((str(k), v) for k, v in Counter(train_labels).items()))
    val_counts = dict(sorted((str(k), v) for k, v in Counter(val_labels).items()))

    manifest = {
        "seed": seed,
        "total_train_pool": len(filenames),
        "train_samples": len(train_files),
        "val_samples": len(val_files),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "train_files": train_files,
        "val_files": val_files,
    }

    out_path = root / "dataset_split.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved split manifest: {out_path}")
    print(f"  Train={len(train_files)} counts={train_counts}")
    print(f"  Val={len(val_files)} counts={val_counts}")


if __name__ == "__main__":
    main()
