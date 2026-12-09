"""Pure-runtime evaluator for FaRL-CMRGNet on real-world occluded FED-RO."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import RAFDB_CLASS_NAMES
from data.landmark_mapping import FLIP_PERMUTATION, REGION_ORDER
from evaluation.evaluator import flip_landmarks_tensor
from models.cm_rgnet import FaRLCMRGNet
from training.train import _region_valid_mask, get_transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Canonical map onto RAFDB_CLASS_NAMES:
# 0:Surprise, 1:Fear, 2:Disgust, 3:Happiness, 4:Sadness, 5:Anger, 6:Neutral
TEXT_TO_RAFDB_ID: Dict[str, int] = {
    "surprise": 0, "surprised": 0, "su": 0,
    "fear": 1, "fearful": 1, "fe": 1,
    "disgust": 2, "disgusted": 2, "di": 2,
    "happiness": 3, "happy": 3, "ha": 3,
    "sadness": 4, "sad": 4, "sa": 4,
    "anger": 5, "angry": 5, "an": 5,
    # Official FED-RO archives spell Neutral as "neural"
    "neutral": 6, "neural": 6, "ne": 6,
}

FER2013_TO_RAFDB: Dict[int, int] = {
    0: 5,  # Angry -> Anger
    1: 2,  # Disgust -> Disgust
    2: 1,  # Fear -> Fear
    3: 3,  # Happy -> Happiness
    4: 4,  # Sad -> Sadness
    5: 0,  # Surprise -> Surprise
    6: 6,  # Neutral -> Neutral
}


def resolve_fedro_label(token: str, scheme: str = "auto") -> int:
    """Resolve a folder name or label token into RAF-DB 0..6 class index."""
    cleaned = str(token).strip().lower()
    if cleaned in TEXT_TO_RAFDB_ID:
        return TEXT_TO_RAFDB_ID[cleaned]

    if "_" in cleaned or "-" in cleaned:
        parts = [p for p in cleaned.replace("-", "_").split("_") if p]
        for part in parts:
            if part in TEXT_TO_RAFDB_ID:
                return TEXT_TO_RAFDB_ID[part]

    try:
        num = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"Unrecognized FED-RO class label '{token}'.") from exc

    if scheme == "rafdb_1based" and 1 <= num <= 7:
        return num - 1
    if scheme == "rafdb_0based" and 0 <= num <= 6:
        return num
    if scheme == "fer2013_0based" and num in FER2013_TO_RAFDB:
        return FER2013_TO_RAFDB[num]

    raise ValueError(
        f"Numeric label '{token}' is ambiguous under scheme='{scheme}'. "
        "Specify --label-scheme as rafdb_1based, rafdb_0based, or fer2013_0based."
    )


class FEDRODataset(Dataset):
    """Dataset loader for prepared FED-RO images + optional (68, 6) landmarks."""

    def __init__(self, fedro_root: str | Path, image_transform=None) -> None:
        self.root = Path(fedro_root)
        self.image_transform = image_transform
        self.samples = self._discover_samples()
        if not self.samples:
            raise FileNotFoundError(
                f"No FED-RO images found under {self.root}. Run scripts/prepare_fedro.py first "
                "or provide class subfolders (angry, disgust, fear, happy, neutral, sad, surprise)."
            )

    def _discover_samples(self) -> List[Dict]:
        manifest_path = self.root / "fedro_manifest.json"
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            samples = []
            for item in data.get("samples", []):
                img_path = self.root / item["image"]
                lm_rel = item.get("landmark")
                lm_path = (self.root / lm_rel) if lm_rel else None
                samples.append({
                    "image_path": img_path,
                    "landmark_path": lm_path,
                    "label": int(item["label"]),
                })
            return samples

        # Fallback: scan aligned/<class> or <root>/<class>
        scan_root = self.root / "aligned" if (self.root / "aligned").is_dir() else self.root
        lm_root = self.root / "landmarks"
        samples = []
        for cls_dir in sorted(p for p in scan_root.iterdir() if p.is_dir()):
            try:
                label = resolve_fedro_label(cls_dir.name, scheme="auto")
            except ValueError:
                continue
            for img_path in sorted(cls_dir.rglob("*")):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    rel = img_path.relative_to(scan_root)
                    cand_lm = lm_root / rel.with_suffix(".npy")
                    samples.append({
                        "image_path": img_path,
                        "landmark_path": cand_lm if cand_lm.exists() else None,
                        "label": label,
                    })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.samples[idx]
        with Image.open(rec["image_path"]) as pil_img:
            img = pil_img.convert("RGB")

        img_t = self.image_transform(img) if self.image_transform is not None else img
        lm_path: Optional[Path] = rec["landmark_path"]
        if lm_path is not None and lm_path.exists():
            lm_np = np.load(lm_path).astype(np.float32)
        else:
            lm_np = np.zeros((68, 6), dtype=np.float32)

        detected = bool(lm_np[:, 5].mean() >= 0.5)
        return {
            "image": img_t,
            "landmarks": torch.from_numpy(lm_np),
            "label": rec["label"],
            "detected": detected,
        }


def _build_model_from_checkpoint(
    ckpt: Dict,
    fallback_cfg: Dict,
    device: torch.device,
    force_image_only: bool = False,
) -> Tuple[FaRLCMRGNet, Dict]:
    ckpt_args = ckpt.get("args", {})
    eval_cfg = ckpt.get("config", fallback_cfg)
    variant = ckpt_args.get("variant", "full")
    image_only = force_image_only or (ckpt_args.get("stage") == "image_only") or (variant == "image_only")

    model = FaRLCMRGNet(
        num_classes=eval_cfg["dataset"]["num_classes"],
        proj_dim=eval_cfg["model"]["proj_dim"],
        gat_hidden_dim=eval_cfg["model"]["gat_hidden_dim"],
        gat_heads=eval_cfg["model"]["gat_num_heads"],
        gat_dropout=eval_cfg["model"]["gat_dropout"],
        unfreeze_last_n_blocks=0,
        drop_path_rate=float(eval_cfg["model"].get("drop_path_rate", 0.12)),
        backbone_type=eval_cfg["model"].get("backbone_type", "farl_vit_b16"),
        freeze_cnn_stem=bool(eval_cfg["model"].get("freeze_cnn_stem", False)),
        detach_gate=(variant != "coupled_gate"),
        use_visual_gate=(variant != "geom_only_gate"),
        image_only=image_only,
    ).to(device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    meta = {
        "backbone_type": eval_cfg["model"].get("backbone_type", "farl_vit_b16"),
        "variant": variant,
        "image_only": image_only,
        "epoch": ckpt.get("epoch"),
        "image_size": int(eval_cfg["dataset"]["image_size"]),
    }
    return model, meta


def _summarize_classification(labels: np.ndarray, preds: np.ndarray) -> Dict:
    cls_labels = list(range(len(RAFDB_CLASS_NAMES)))
    return {
        "count": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, labels=cls_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, labels=cls_labels, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(labels, preds, labels=cls_labels)),
        "per_class_f1": f1_score(labels, preds, labels=cls_labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(labels, preds, labels=cls_labels).tolist(),
    }


def _mean_by_region(tensor_list: List[torch.Tensor]) -> Optional[Dict[str, float]]:
    if not tensor_list:
        return None
    means = torch.cat(tensor_list, dim=0).float().mean(dim=0).numpy()
    return {name: float(means[i]) for i, name in enumerate(REGION_ORDER)}


@torch.no_grad()
def eval_fedro_mode(
    model: FaRLCMRGNet,
    loader: DataLoader,
    device: torch.device,
    force_gate: Optional[str] = None,
    max_batches: int = 0,
    use_amp: bool = True,
    use_tta: bool = False,
) -> Dict:
    """Evaluate a checkpoint on real-world FED-RO images under clean or forced-gate mode."""
    model.eval()
    flip_perm = torch.as_tensor(FLIP_PERMUTATION, device=device, dtype=torch.long)
    preds_all, labels_all, det_all = [], [], []
    r_hat_all, g_used_all = [], []
    r_hat_det, g_used_det = [], []

    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        imgs = batch["image"].to(device)
        lms = batch["landmarks"].to(device)
        lbls = batch["label"].to(device)
        detected = batch["detected"].to(device).bool()

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(imgs, None if model.image_only else lms, force_gate=force_gate)
            probs = F.softmax(out["logits"].float(), dim=-1)
            r_hat = out["r_hat"] if not model.image_only else None
            g_used = out["g_used"] if not model.image_only else None

            if use_tta:
                imgs_f = torch.flip(imgs, dims=[3])
                lms_f = None if model.image_only else flip_landmarks_tensor(lms, flip_perm)
                out_f = model(imgs_f, lms_f, force_gate=force_gate)
                probs = 0.5 * (probs + F.softmax(out_f["logits"].float(), dim=-1))
                if not model.image_only:
                    r_hat = 0.5 * (r_hat + out_f["r_hat"])
                    g_used = 0.5 * (g_used + out_f["g_used"])

        preds_all.append(probs.argmax(dim=-1).cpu())
        labels_all.append(lbls.cpu())
        det_all.append(detected.cpu())

        if not model.image_only:
            r_hat_all.append(r_hat.cpu())
            g_used_all.append(g_used.cpu())
            all4_valid = (_region_valid_mask(lms) > 0.5).all(dim=1)
            if all4_valid.any():
                r_hat_det.append(r_hat[all4_valid].cpu())
                g_used_det.append(g_used[all4_valid].cpu())

    preds = torch.cat(preds_all).numpy()
    labels = torch.cat(labels_all).numpy()
    det_mask = torch.cat(det_all).numpy().astype(bool)

    res = _summarize_classification(labels, preds)
    num_det = int(det_mask.sum())
    num_tot = int(len(det_mask))
    res["num_detected"] = num_det
    res["fallback_rate"] = float(1.0 - (num_det / max(num_tot, 1)))

    if 0 < num_det < num_tot:
        res["detected_subset"] = _summarize_classification(labels[det_mask], preds[det_mask])
        res["fallback_subset"] = _summarize_classification(labels[~det_mask], preds[~det_mask])

    if not model.image_only:
        res["per_region_r_hat_all"] = _mean_by_region(r_hat_all)
        res["per_region_g_used_all"] = _mean_by_region(g_used_all)
        if r_hat_det:
            res["per_region_r_hat_detected"] = _mean_by_region(r_hat_det)
            res["per_region_g_used_detected"] = _mean_by_region(g_used_det)
    return res


def parse_checkpoint_specs(
    checkpoint_arg: Optional[str], checkpoints_args: Sequence[str]
) -> List[Tuple[str, Path]]:
    """Parse --checkpoint and --checkpoints name=path arguments into ordered (label, Path) list."""
    specs: List[Tuple[str, Path]] = []
    if checkpoint_arg:
        p = Path(checkpoint_arg)
        specs.append((f"{p.parent.name}/{p.stem}", p))
    for item in checkpoints_args:
        if "=" in item:
            name, raw_path = item.split("=", 1)
            specs.append((name.strip(), Path(raw_path.strip())))
        else:
            p = Path(item.strip())
            specs.append((f"{p.parent.name}/{p.stem}", p))
    if not specs:
        raise ValueError("Provide at least one checkpoint via --checkpoint or --checkpoints.")
    return specs


def _format_r_hat(r_dict: Optional[Dict[str, float]]) -> str:
    if not r_dict:
        return "-"
    return ",".join(f"{r_dict[r]:.3f}" for r in REGION_ORDER)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FaRL-CMRGNet checkpoints on FED-RO")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent.parent / "configs" / "base_config.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None, help="Single checkpoint path")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="Named checkpoints: label=path ...")
    parser.add_argument("--fedro-root", type=str, default=str(Path(__file__).resolve().parent.parent / "fedro"))
    parser.add_argument("--save-dir", type=str, default=str(Path(__file__).resolve().parent.parent / "results" / "fedro_eval"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable 2-view synchronized horizontal-flip TTA")
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        fallback_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = parse_checkpoint_specs(args.checkpoint, args.checkpoints)
    fedro_root = Path(args.fedro_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    use_amp = bool(fallback_cfg["training"].get("use_amp", True))

    all_results: Dict[str, Dict] = {
        "fedro_root": str(fedro_root),
        "tta": bool(args.tta),
        "class_names": RAFDB_CLASS_NAMES,
        "region_order": list(REGION_ORDER),
        "checkpoints": {},
    }

    loader_cache: Dict[int, DataLoader] = {}
    summary_rows: List[str] = []

    for label, ckpt_path in specs:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model, meta = _build_model_from_checkpoint(
            ckpt, fallback_cfg, device, force_image_only=args.image_only
        )
        img_size = meta["image_size"]
        if img_size not in loader_cache:
            _, val_tfm = get_transforms(img_size)
            ds = FEDRODataset(fedro_root, image_transform=val_tfm)
            nw = args.num_workers if args.max_batches == 0 else 0
            loader_cache[img_size] = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
        loader = loader_cache[img_size]

        modes = [("image_only", None)] if model.image_only else [
            ("learned", None),
            ("forced_ones", "ones"),
            ("forced_zeros", "zeros"),
        ]
        ckpt_res: Dict[str, Dict] = {"meta": {**meta, "checkpoint": str(ckpt_path)}, "modes": {}}
        for mode_name, fg in modes:
            res = eval_fedro_mode(
                model, loader, device, force_gate=fg,
                max_batches=args.max_batches, use_amp=use_amp, use_tta=args.tta,
            )
            ckpt_res["modes"][mode_name] = res
            r_str = _format_r_hat(res.get("per_region_r_hat_detected") or res.get("per_region_r_hat_all"))
            summary_rows.append(
                f"{label:22s} | {meta['backbone_type']:21s} | {mode_name:12s} | "
                f"Acc={res['accuracy']*100:6.2f}% | F1={res['macro_f1']*100:6.2f}% | "
                f"Fallback={res['fallback_rate']*100:5.1f}% | r_hat=[{r_str}]"
            )
        all_results["checkpoints"][label] = ckpt_res

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    header = (
        f"FED-RO Evaluation Summary (tta={args.tta}, samples={len(loader_cache[next(iter(loader_cache))].dataset)})\n"
        + "-" * 118
    )
    print(header)
    for row in summary_rows:
        print(row)
    print("-" * 118)

    out_json = save_dir / "fedro_eval_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved FED-RO metrics to {out_json}")


if __name__ == "__main__":
    main()
