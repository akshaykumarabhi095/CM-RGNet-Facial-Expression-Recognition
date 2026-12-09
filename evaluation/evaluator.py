"""Final evaluator for FaRL-CMRGNet: clean metrics, counterfactual gate checks, and ECE."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.corruption import CrossModalOcclusionSimulator
from data.dataset import RAFDB_CLASS_NAMES, RAFDBv2Dataset
from data.landmark_mapping import FLIP_PERMUTATION
from models.cm_rgnet import FaRLCMRGNet
from training.train import _region_valid_mask, get_transforms


def flip_landmarks_tensor(lms: torch.Tensor, flip_perm: torch.Tensor) -> torch.Tensor:
    """Horizontally flip (B, 68, 6) landmark coordinates and swap L/R indices on tensor."""
    flipped = lms.clone()
    flipped[:, :, 0] = 1.0 - flipped[:, :, 0]
    flipped[:, :, 2] = 1.0 - flipped[:, :, 2]
    return flipped[:, flip_perm, :]


def compute_ece(preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Prediction-binned ECE for reliability regression r_hat vs r_target."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(preds), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (preds >= lo) & (preds <= hi if i == n_bins - 1 else preds < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(preds[mask].mean()) - float(targets[mask].mean()))
    return float(ece)


@torch.no_grad()
def eval_condition(
    model: FaRLCMRGNet,
    loader: DataLoader,
    simulator: CrossModalOcclusionSimulator,
    device: torch.device,
    occ_mode: str = "clean",
    force_gate: str | None = None,
    max_batches: int = 0,
    use_amp: bool = True,
    use_tta: bool = False,
) -> Dict:
    from data.landmark_mapping import REGION_ORDER
    model.eval()
    flip_perm = torch.as_tensor(FLIP_PERMUTATION, device=device, dtype=torch.long)
    preds_all, labels_all, r_hat_all, r_tgt_all = [], [], [], []
    r_hat_reg_valid, r_tgt_reg_valid = [], []

    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        imgs = batch["image"].to(device)
        lms = batch["landmarks"].to(device)
        lbls = batch["label"].to(device)

        if occ_mode != "clean":
            imgs, lms, r_tgt = simulator(imgs, lms, mode=occ_mode)
        else:
            r_tgt = _region_valid_mask(lms)

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(imgs, None if model.image_only else lms, force_gate=force_gate)
            probs = F.softmax(out["logits"].float(), dim=-1)
            r_hat = out["r_hat"] if not model.image_only else None
            if use_tta:
                imgs_f = torch.flip(imgs, dims=[3])
                lms_f = None if model.image_only else flip_landmarks_tensor(lms, flip_perm)
                out_f = model(imgs_f, lms_f, force_gate=force_gate)
                probs = 0.5 * (probs + F.softmax(out_f["logits"].float(), dim=-1))
                if not model.image_only:
                    r_hat = 0.5 * (r_hat + out_f["r_hat"])

        preds_all.append(probs.argmax(dim=-1).cpu())
        labels_all.append(lbls.cpu())
        if not model.image_only:
            valid = _region_valid_mask(lms) > 0.5
            r_hat_all.append(r_hat[valid].cpu())
            r_tgt_all.append(r_tgt[valid].cpu())
            all4_valid = valid.all(dim=1)
            if all4_valid.any():
                r_hat_reg_valid.append(r_hat[all4_valid].cpu())
                r_tgt_reg_valid.append(r_tgt[all4_valid].cpu())

    preds = torch.cat(preds_all).numpy()
    labels = torch.cat(labels_all).numpy()
    cls_labels = list(range(len(RAFDB_CLASS_NAMES)))
    res = {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, labels=cls_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, labels=cls_labels, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(labels, preds, labels=cls_labels)),
        "per_class_f1": f1_score(labels, preds, labels=cls_labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(labels, preds, labels=cls_labels).tolist(),
    }
    if r_hat_all:
        rp = torch.cat(r_hat_all).float().numpy()
        rt = torch.cat(r_tgt_all).float().numpy()
        res["reliability_mae"] = float(np.abs(rp - rt).mean())
        res["reliability_ece"] = compute_ece(rp, rt)
    if r_hat_reg_valid:
        rh_reg = torch.cat(r_hat_reg_valid).float().mean(dim=0).numpy()
        rt_reg = torch.cat(r_tgt_reg_valid).float().mean(dim=0).numpy()
        res["per_region_r_hat"] = {name: float(rh_reg[i]) for i, name in enumerate(REGION_ORDER)}
        res["per_region_r_target"] = {name: float(rt_reg[i]) for i, name in enumerate(REGION_ORDER)}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FaRL-CMRGNet checkpoint")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent.parent / "configs" / "base_config.yaml"))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable 2-view synchronized horizontal-flip TTA")
    parser.add_argument("--occ-style", type=str, default="solid", choices=["solid", "mixed", "textured"])
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root) if args.data_root else (Path(args.config).resolve().parent.parent / cfg["dataset"]["root"])
    _, val_tfm = get_transforms(cfg["dataset"]["image_size"])

    ds = RAFDBv2Dataset(
        data_root, split=args.split, image_transform=val_tfm,
        split_manifest=cfg["dataset"]["split_manifest"],
        train_dir=cfg["dataset"]["train_dir"], test_dir=cfg["dataset"]["test_dir"],
        landmark_dir=cfg["dataset"]["landmark_dir"], flip_prob=0.0,
    )
    nw = cfg["dataset"]["num_workers"] if args.max_batches == 0 else 0
    loader = DataLoader(ds, batch_size=cfg["training"]["stage2_batch_size"], shuffle=False, num_workers=nw)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    eval_cfg = ckpt.get("config", cfg)
    variant = ckpt_args.get("variant", "full")
    image_only = args.image_only or (ckpt_args.get("stage") == "image_only") or (variant == "image_only")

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

    simulator = CrossModalOcclusionSimulator(
        tau_err=cfg["loss"]["tau_err"], p_corrupt=1.0, occ_style=args.occ_style
    )
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    use_amp = cfg["training"]["use_amp"]
    default_gate = "ones" if variant == "forced_ones" else None
    report = {
        "split": args.split, "samples": len(ds), "variant": variant,
        "tta": bool(args.tta), "occ_style": args.occ_style,
    }
    report["clean_learned"] = eval_condition(
        model, loader, simulator, device, occ_mode="clean", force_gate=default_gate,
        max_batches=args.max_batches, use_amp=use_amp, use_tta=args.tta,
    )

    if not image_only:
        for mode in ["mask", "sunglasses", "geom_drift"]:
            report[f"{mode}_learned"] = eval_condition(
                model, loader, simulator, device, occ_mode=mode, force_gate=default_gate,
                max_batches=args.max_batches, use_amp=use_amp, use_tta=args.tta,
            )
            report[f"{mode}_forced_ones"] = eval_condition(
                model, loader, simulator, device, occ_mode=mode, force_gate="ones",
                max_batches=args.max_batches, use_amp=use_amp, use_tta=args.tta,
            )
            report[f"{mode}_forced_zeros"] = eval_condition(
                model, loader, simulator, device, occ_mode=mode, force_gate="zeros",
                max_batches=args.max_batches, use_amp=use_amp, use_tta=args.tta,
            )

    with open(save_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Evaluation ({args.split}) saved to {save_dir / 'eval_metrics.json'}")
    print(f"  Clean: Acc={report['clean_learned']['accuracy']:.4f}, Macro-F1={report['clean_learned']['macro_f1']:.4f}")
    if not image_only:
        for mode in ["mask", "sunglasses", "geom_drift"]:
            print(
                f"  {mode:11s} -> Learned={report[f'{mode}_learned']['macro_f1']:.4f} | "
                f"Forced g=1={report[f'{mode}_forced_ones']['macro_f1']:.4f} | "
                f"Forced g=0={report[f'{mode}_forced_zeros']['macro_f1']:.4f}"
            )


if __name__ == "__main__":
    main()
