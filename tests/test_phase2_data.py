"""Verification tests for Phase 1 & Phase 2 inside @NEW."""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import RAFDBv2Dataset, flip_landmarks_6col
from data.transforms import PhotometricRandAugment, SyncedGeometricAugment


def run_checks() -> None:
    root = Path(__file__).resolve().parent.parent / "raf_db"

    with open(root / "dataset_split.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["train_samples"] == 9816
    assert manifest["val_samples"] == 2455
    assert set(manifest["train_files"]).isdisjoint(set(manifest["val_files"]))

    ds_train = RAFDBv2Dataset(root, split="train", flip_prob=0.5)
    ds_train_all = RAFDBv2Dataset(root, split="train_all", flip_prob=0.5)
    ds_val = RAFDBv2Dataset(root, split="val", flip_prob=0.0)
    ds_test = RAFDBv2Dataset(root, split="test", flip_prob=0.0)

    assert len(ds_train) == 9816, f"train len={len(ds_train)}"
    assert len(ds_train_all) == 12271, f"train_all len={len(ds_train_all)}"
    assert len(ds_val) == 2455, f"val len={len(ds_val)}"
    assert len(ds_test) == 3068, f"test len={len(ds_test)}"

    # Check sample integrity across train/val/test
    for name, ds in [("train", ds_train), ("val", ds_val), ("test", ds_test)]:
        sample = ds[0]
        assert sample["image"].size == (224, 224), f"{name} img size={sample['image'].size}"
        lm = sample["landmarks"].numpy()
        assert lm.shape == (68, 6), f"{name} lm shape={lm.shape}"
        assert np.isfinite(lm).all(), f"{name} NaN/Inf in landmarks"
        # Columns 0..3 must be in [0, 1], col 4 in [-1, 1], col 5 binary {0, 1}
        assert lm[:, :4].min() >= -1e-5 and lm[:, :4].max() <= 1.0 + 1e-5
        assert np.all(np.isin(lm[:, 5], [0.0, 1.0]))

    # Check horizontal flip preserves region consistency & flips x_img around 0.5
    raw_lm = np.load(root / "landmarks" / "mean_landmarks.npy")
    flipped = flip_landmarks_6col(raw_lm)
    assert flipped.shape == (68, 6)
    # Nose tip (30) should reflect cleanly across x=0.5
    assert abs((raw_lm[30, 0] + flipped[30, 0]) - 1.0) < 1e-4
    # Left/right eye outer corners (36 <-> 45) swap symmetrically
    assert abs((raw_lm[36, 0] + flipped[45, 0]) - 1.0) < 1e-4

    # Check class count parity
    assert sum(ds_train.get_class_counts()) == 9816
    assert sum(ds_val.get_class_counts()) == 2455
    assert sum(ds_test.get_class_counts()) == 3068

    # Check synced geometric & photometric augmentations preserve (68, 6) invariants
    sync_aug = SyncedGeometricAugment(image_size=224, p_crop=1.0, p_affine=1.0)
    photo_aug = PhotometricRandAugment(num_ops=2, magnitude=7)
    aug_img, aug_lm = sync_aug(ds_train[0]["image"], raw_lm)
    aug_img = photo_aug(aug_img)
    assert aug_img.size == (224, 224)
    assert aug_lm.shape == (68, 6) and np.isfinite(aug_lm).all()
    assert aug_lm[:, :4].min() >= 0.0 and aug_lm[:, :4].max() <= 1.0 + 1e-6

    print("ALL PHASE 1-2 DATA CHECKS PASSED!")
    print(f"  Train counts: {ds_train.get_class_counts()}")
    print(f"  Val   counts: {ds_val.get_class_counts()}")
    print(f"  Test  counts: {ds_test.get_class_counts()}")


if __name__ == "__main__":
    run_checks()
