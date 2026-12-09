"""Training pipeline for FaRL-CMRGNet (Stage 1 Gate Calibration & Stage 2 Joint Training)."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.corruption import CrossModalOcclusionSimulator
from data.dataset import RAFDBv2Dataset
from data.transforms import PhotometricRandAugment, SyncedGeometricAugment
from losses.losses import LogitAdjustedCrossEntropy, RegionReliabilityLoss, SupConLoss
from models.cm_rgnet import FaRLCMRGNet

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential moving average shadow copy of trainable floating-point parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad and p.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                backup[n] = p.detach().clone()
                p.copy_(self.shadow[n])
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        for n, p in model.named_parameters():
            if n in backup:
                p.copy_(backup[n])


def get_transforms(image_size: int = 224, random_erasing: bool = False) -> Tuple[T.Compose, T.Compose]:
    tr_ops = [
        T.Resize((image_size, image_size)),
        PhotometricRandAugment(num_ops=2, magnitude=7),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        T.RandomGrayscale(p=0.08),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ]
    if random_erasing:
        tr_ops.append(T.RandomErasing(p=0.35, scale=(0.02, 0.14), ratio=(0.3, 3.3)))
    train_tfm = T.Compose(tr_ops)
    val_tfm = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])
    return train_tfm, val_tfm


def _region_valid_mask(landmarks: torch.Tensor) -> torch.Tensor:
    from data.landmark_mapping import REGION_INDICES, REGION_ORDER
    v = landmarks[:, :, 5]
    return torch.stack([(v[:, REGION_INDICES[r]].mean(dim=1) >= 0.5).to(v.dtype) for r in REGION_ORDER], dim=1)


@torch.no_grad()
def evaluate_validation(
    model: FaRLCMRGNet,
    loader: DataLoader,
    simulator: CrossModalOcclusionSimulator,
    device: torch.device,
    use_amp: bool = True,
    force_gate: str | None = None,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    all_preds, all_labels = [], []
    occ_preds, occ_labels = [], []
    clean_r_err, occ_r_err, mask_mouth_r, mask_brows_r, eye_r_occ = [], [], [], [], []
    stride = max(1, len(loader) // 8)

    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        imgs = batch["image"].to(device, non_blocking=True)
        lms = batch["landmarks"].to(device, non_blocking=True)
        lbls = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(imgs, None if model.image_only else lms, force_gate=force_gate)
        all_preds.append(out["logits"].argmax(dim=-1).cpu())
        all_labels.append(lbls.cpu())

        if not model.image_only:
            valid_m = _region_valid_mask(lms)
            clean_err = (out["r_hat"] - valid_m).abs()
            if valid_m.sum() > 0:
                clean_r_err.append((clean_err * valid_m).sum().item() / valid_m.sum().item())

            # Measure both mixed-occlusion reliability error and isolated mask/sunglasses gates
            if b_idx % stride == 0:
                o_img, o_lm, o_tgt = simulator(imgs, lms, mode="random")
                with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                    o_out = model(o_img, o_lm, force_gate=force_gate)
                occ_preds.append(o_out["logits"].argmax(dim=-1).cpu())
                occ_labels.append(lbls.cpu())
                if valid_m.sum() > 0:
                    o_err = (o_out["r_hat"] - o_tgt).abs()
                    occ_r_err.append((o_err * valid_m).sum().item() / valid_m.sum().item())

                if (valid_m[:, 3] > 0.5).any():
                    keep = valid_m[:, 3] > 0.5
                    m_img, m_lm, _ = simulator(imgs, lms, mode="mask")
                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                        m_out = model(m_img, m_lm)
                    mask_mouth_r.append(m_out["r_hat"][keep, 3].mean().item())
                    mask_brows_r.append(m_out["r_hat"][keep, 1].mean().item())

                    e_img, e_lm, _ = simulator(imgs, lms, mode="sunglasses")
                    with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                        e_out = model(e_img, e_lm)
                    eye_r_occ.append(e_out["r_hat"][keep, 2].mean().item())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    acc = float((preds == labels).mean())
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

    metrics = {"val_acc": acc, "val_macro_f1": macro_f1}
    if occ_preds:
        op = torch.cat(occ_preds).numpy()
        ol = torch.cat(occ_labels).numpy()
        metrics["occ_val_macro_f1"] = float(f1_score(ol, op, average="macro", zero_division=0))
    if clean_r_err:
        c_mae = float(np.mean(clean_r_err))
        o_mae = float(np.mean(occ_r_err)) if occ_r_err else c_mae
        metrics["clean_r_mae"] = c_mae
        metrics["occ_r_mae"] = o_mae
        metrics["val_total_r_mae"] = 0.5 * (c_mae + o_mae)
    if mask_mouth_r:
        metrics["mask_r_mouth"] = float(np.mean(mask_mouth_r))
        metrics["mask_r_brows"] = float(np.mean(mask_brows_r))
    if eye_r_occ:
        metrics["sunglasses_r_eyes"] = float(np.mean(eye_r_occ))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FaRL-CMRGNet")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent.parent / "configs" / "base_config.yaml"))
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None, help="Path to FaRL-Base-Patch16-LAIONFace20M-ep64.pth")
    parser.add_argument("--cnn-weights", type=str, default=None, help="Optional path to InsightFace Glint360K/MS1MV3 R50 weights")
    parser.add_argument("--init-ckpt", type=str, default=None, help="Warm-start checkpoint from Stage 1 or Baseline")
    parser.add_argument(
        "--gate-ckpt",
        type=str,
        default=None,
        help="Optional Stage 1 checkpoint supplying landmark_encoder and gate_module weights",
    )
    parser.add_argument("--train-all", action="store_true", help="Train on all 12,271 RAF-DB train images (only after hyperparameter lock)")
    parser.add_argument("--stage", type=str, default="stage2_joint", choices=["stage1_gate", "stage2_joint", "image_only"])
    parser.add_argument("--variant", type=str, default="full", choices=["full", "coupled_gate", "forced_ones", "geom_only_gate", "image_only"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--occ-style", type=str, default=None, choices=["solid", "mixed", "textured"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent.parent / "outputs" / "run"))
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per epoch for local smoke tests")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_stage1 = args.stage == "stage1_gate"
    is_img_only = args.stage == "image_only" or args.variant == "image_only"
    detach_gate = args.variant != "coupled_gate"
    use_visual_gate = args.variant != "geom_only_gate"
    force_gate = "ones" if args.variant == "forced_ones" else None

    data_root = Path(args.data_root) if args.data_root else (Path(args.config).resolve().parent.parent / cfg["dataset"]["root"])
    img_size = cfg["dataset"]["image_size"]
    train_tfm, val_tfm = get_transforms(img_size, random_erasing=is_img_only)
    synced_aug = SyncedGeometricAugment(image_size=img_size, p_crop=0.65, p_affine=0.65)
    train_split = "train_all" if args.train_all else "train"
    ds_train = RAFDBv2Dataset(
        data_root, split=train_split, image_transform=train_tfm,
        synced_transform=synced_aug,
        split_manifest=cfg["dataset"]["split_manifest"],
        train_dir=cfg["dataset"]["train_dir"], test_dir=cfg["dataset"]["test_dir"],
        landmark_dir=cfg["dataset"]["landmark_dir"], flip_prob=0.5,
    )
    ds_val = RAFDBv2Dataset(
        data_root, split="val", image_transform=val_tfm,
        split_manifest=cfg["dataset"]["split_manifest"],
        train_dir=cfg["dataset"]["train_dir"], test_dir=cfg["dataset"]["test_dir"],
        landmark_dir=cfg["dataset"]["landmark_dir"], flip_prob=0.0,
    )

    bs = args.batch_size or (cfg["training"]["stage1_batch_size"] if is_stage1 else cfg["training"]["stage2_batch_size"])
    epochs = args.epochs or (cfg["training"]["stage1_epochs"] if is_stage1 else cfg["training"]["stage2_epochs"])
    nw = cfg["dataset"]["num_workers"] if args.max_batches == 0 else 0

    train_loader = DataLoader(
        ds_train, batch_size=bs, shuffle=True, num_workers=nw,
        pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0), drop_last=(args.max_batches == 0),
    )
    val_loader = DataLoader(
        ds_val, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0),
    )

    backbone_type = cfg["model"].get("backbone_type", "farl_vit_b16")
    model = FaRLCMRGNet(
        num_classes=cfg["dataset"]["num_classes"],
        proj_dim=cfg["model"]["proj_dim"],
        gat_hidden_dim=cfg["model"]["gat_hidden_dim"],
        gat_heads=cfg["model"]["gat_num_heads"],
        gat_dropout=cfg["model"]["gat_dropout"],
        weights_path=args.weights,
        unfreeze_last_n_blocks=cfg["model"]["unfreeze_last_n_blocks"],
        drop_path_rate=float(cfg["model"].get("drop_path_rate", 0.12)),
        backbone_type=backbone_type,
        cnn_weights_path=args.cnn_weights,
        freeze_cnn_stem=bool(cfg["model"].get("freeze_cnn_stem", False)),
        detach_gate=detach_gate,
        use_visual_gate=use_visual_gate,
        cosine_tau_init=cfg["model"]["cosine_tau_init"],
        image_only=is_img_only,
    ).to(device)

    def _load_filtered(ckpt_path: str, prefix_filter: Tuple[str, ...] | None = None) -> Tuple[int, int, int]:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        model_sd = model.state_dict()
        filtered_sd = {
            k: v for k, v in sd.items()
            if (prefix_filter is None or k.startswith(prefix_filter))
            and k in model_sd and model_sd[k].shape == v.shape
        }
        skipped_shape = sum(
            1 for k in sd
            if (prefix_filter is None or k.startswith(prefix_filter)) and k not in filtered_sd
        )
        missing, _ = model.load_state_dict(filtered_sd, strict=False)
        return len(filtered_sd), skipped_shape, len(missing)

    if args.init_ckpt:
        n_matched, skipped_shape, n_missing = _load_filtered(args.init_ckpt)
        print(
            f"Loaded init checkpoint: {n_matched} matched, "
            f"{skipped_shape} skipped (shape/key diff), {n_missing} newly initialized"
        )
    if args.gate_ckpt:
        g_matched, g_skipped, g_missing = _load_filtered(
            args.gate_ckpt, prefix_filter=("landmark_encoder.", "gate_module.")
        )
        print(
            f"Loaded gate checkpoint: {g_matched} matched (landmark_encoder + gate_module), "
            f"{g_skipped} skipped, {g_missing} remaining unmatched"
        )

    wd = cfg["training"]["weight_decay"]
    no_decay_tokens = ("bias", "norm", "ln_", "tau", "embedding", "region_emb", "res_scale")

    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        return p.ndim <= 1 or any(t in name.lower() for t in no_decay_tokens)

    if is_stage1:
        model.freeze_backbone_all()
        s1_named = list(model.landmark_encoder.named_parameters()) + list(model.gate_module.named_parameters())
        params = [
            {"params": [p for n, p in s1_named if p.requires_grad and not _is_no_decay(n, p)], "lr": cfg["training"]["stage1_lr"], "weight_decay": wd},
            {"params": [p for n, p in s1_named if p.requires_grad and _is_no_decay(n, p)], "lr": cfg["training"]["stage1_lr"], "weight_decay": 0.0},
        ]
    else:
        layer_decay = float(cfg["training"].get("backbone_layer_decay", 0.88))
        lr_bb = float(cfg["training"]["lr_backbone"])
        lr_cnn = float(cfg["training"].get("lr_cnn", lr_bb))
        lr_new = float(cfg["training"]["lr_new_modules"])
        num_blocks = len(model.backbone.visual.transformer.resblocks)
        grouped: Dict[Tuple[float, float], list] = {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            w_decay = 0.0 if _is_no_decay(n, p) else wd
            vit_sub = None
            if n.startswith("backbone.visual."):
                vit_sub = n[len("backbone.visual."):]
            elif n.startswith("backbone.farl.visual."):
                vit_sub = n[len("backbone.farl.visual."):]

            if vit_sub is not None:
                if vit_sub.startswith("transformer.resblocks."):
                    blk_idx = int(vit_sub.split(".")[2])
                    depth = max(0, (num_blocks - 1) - blk_idx)
                    lr = lr_bb * (layer_decay ** depth)
                elif vit_sub.startswith("ln_post"):
                    lr = lr_bb
                else:
                    lr = lr_bb * (layer_decay ** num_blocks)
            elif n.startswith("backbone.cnn.net."):
                lr = lr_cnn
            else:
                lr = lr_new
            grouped.setdefault((lr, w_decay), []).append(p)
        params = [{"params": ps, "lr": lr, "weight_decay": w_d} for (lr, w_d), ps in grouped.items()]

    params = [g for g in params if len(g["params"]) > 0]
    optimizer = torch.optim.AdamW(params)
    warmup_ep = 0 if is_stage1 else min(3, max(0, epochs // 5))
    if warmup_ep > 0 and epochs > warmup_ep:
        sched_w = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_ep)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_ep)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [sched_w, sched_c], milestones=[warmup_ep])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["training"]["use_amp"] and device.type == "cuda"))

    cls_loss_fn = LogitAdjustedCrossEntropy(
        ds_train.get_class_counts(),
        tau=cfg["loss"]["logit_adj_tau"],
        label_smoothing=cfg["loss"].get("label_smoothing", 0.02),
    ).to(device)
    rel_loss_fn = RegionReliabilityLoss().to(device)
    supcon_fn = SupConLoss(temperature=0.1).to(device)
    p_corrupt = float(
        cfg["training"].get("stage1_p_corrupt", 0.85)
        if is_stage1
        else cfg["training"].get("stage2_p_corrupt", 0.25)
    )
    occ_style = args.occ_style or cfg["training"].get("occ_style", "solid")
    simulator = CrossModalOcclusionSimulator(
        tau_err=cfg["loss"]["tau_err"], p_corrupt=p_corrupt, occ_style=occ_style
    )
    eval_simulator = CrossModalOcclusionSimulator(
        tau_err=cfg["loss"]["tau_err"], p_corrupt=1.0, occ_style=occ_style
    )

    best_score = -1.0 if not is_stage1 else 1e9
    best_clean_f1 = -1.0
    ema_decay = 0.0 if is_stage1 else float(cfg["training"].get("ema_decay", 0.0))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    lm_aux_weight = float(cfg["loss"].get("lm_aux_weight", 0.25))
    history = []

    print(
        f"Start {args.stage} (variant={args.variant}, backbone={backbone_type}, occ={occ_style}) on {device} "
        f"| epochs={epochs} | train={len(ds_train)} | val={len(ds_val)}"
    )
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        steps = 0

        for b_idx, batch in enumerate(train_loader):
            if args.max_batches > 0 and b_idx >= args.max_batches:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            lms = batch["landmarks"].to(device, non_blocking=True)
            lbls = batch["label"].to(device, non_blocking=True)

            if not is_img_only:
                imgs, lms, r_target = simulator(imgs, lms, mode="random")
                reg_valid = _region_valid_mask(lms)
            else:
                r_target, reg_valid = None, None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cfg["training"]["use_amp"] and device.type == "cuda")):
                out = model(imgs, None if is_img_only else lms, force_gate=force_gate)
                if is_stage1:
                    loss = rel_loss_fn(out["r_hat"], r_target, reg_valid)
                else:
                    l_cls = cls_loss_fn(out["logits"], lbls)
                    l_sc = supcon_fn(out["supcon_emb"], lbls) * cfg["loss"]["supcon_weight"]
                    loss = l_cls + l_sc
                    if not is_img_only and force_gate is None:
                        l_rel = rel_loss_fn(out["r_hat"], r_target, reg_valid) * cfg["loss"]["reliability_weight"]
                        loss = loss + l_rel
                    if not is_img_only and lm_aux_weight > 0.0 and "lm_aux_logits" in out:
                        valid_sample = reg_valid.max(dim=1).values > 0.5
                        if valid_sample.any():
                            l_aux = cls_loss_fn(out["lm_aux_logits"][valid_sample], lbls[valid_sample])
                            loss = loss + lm_aux_weight * l_aux

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            if ema is not None and not (scaler.is_enabled() and scaler.get_scale() < scale_before):
                ema.update(model)

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        ema_backup = ema.swap_in(model) if ema is not None else None
        val_m = evaluate_validation(
            model, val_loader, eval_simulator, device,
            use_amp=cfg["training"]["use_amp"], force_gate=force_gate, max_batches=args.max_batches,
        )
        rec = {"epoch": ep, "train_loss": total_loss / max(steps, 1), "elapsed_s": round(time.time() - t0, 1), **val_m}
        history.append(rec)
        print(f"Ep {ep:03d}/{epochs:03d} | {rec}")

        if is_stage1:
            score = val_m.get("val_total_r_mae", 0.0)
            improved = score < best_score
        elif args.train_all:
            score = val_m["val_macro_f1"]
            improved = ep == epochs
        else:
            clean_f1 = val_m["val_macro_f1"]
            occ_f1 = val_m.get("occ_val_macro_f1", clean_f1)
            score = clean_f1 if is_img_only else (0.85 * clean_f1 + 0.15 * occ_f1)
            can_save = (ep > warmup_ep) or (epochs <= warmup_ep)
            improved = can_save and (score > best_score)
            if can_save and not is_img_only and clean_f1 > best_clean_f1:
                best_clean_f1 = clean_f1
                torch.save(
                    {"epoch": ep, "model_state_dict": model.state_dict(), "metrics": rec, "args": vars(args), "config": cfg},
                    out_dir / "best_clean_model.pth",
                )
        if improved:
            best_score = score
            torch.save(
                {"epoch": ep, "model_state_dict": model.state_dict(), "metrics": rec, "args": vars(args), "config": cfg},
                out_dir / "best_model.pth",
            )
        if ep == epochs and not is_stage1:
            torch.save(
                {"epoch": ep, "model_state_dict": model.state_dict(), "metrics": rec, "args": vars(args), "config": cfg},
                out_dir / "last_model.pth",
            )
        if ema is not None and ema_backup is not None:
            ema.restore(model, ema_backup)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Artifacts saved in {out_dir}")


if __name__ == "__main__":
    main()
