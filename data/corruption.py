"""Paired RGB occlusion + geometric landmark corruption simulator.

Generates training/validation corruptions where:
  - RGB image pixels can receive surgical masks, sunglasses, or regional block/blur patches
    (while landmarks either drift realistically or remain falsely 'clean' as MediaPipe hallucinates).
  - Supports 'solid' (uniform RGB rectangles), 'textured' (in-batch CutPaste, directional
    gradients, heavy blur, elliptical/diagonal/curved masks), or 'mixed' (75% textured + 25% solid).
  - Landmark coordinates can suffer regional jitter, dropout, or translation.
Computes exact 4-region ground-truth reliability targets [jaw, brows, eyes_nose, mouth]
that capture BOTH pixel visibility AND geometric accuracy.
"""

import math
from typing import Tuple
import torch
import torch.nn.functional as F

from data.landmark_mapping import REGION_INDICES, REGION_ORDER


def _compute_region_validity(landmarks: torch.Tensor) -> torch.Tensor:
    """Return (B, 4) fraction of valid_flag==1 points per region."""
    valid = landmarks[:, :, 5]
    regs = [valid[:, REGION_INDICES[name]].mean(dim=1) for name in REGION_ORDER]
    return torch.stack(regs, dim=1)


def _draw_box_on_tensor(
    img: torch.Tensor,
    y1: float,
    y2: float,
    x1: float,
    x2: float,
    fill_rgb: torch.Tensor,
) -> None:
    """In-place normalized rectangular RGB occlusion on (3, H, W) tensor."""
    _, h, w = img.shape
    iy1, iy2 = max(0, int(y1 * h)), min(h, int(y2 * h))
    ix1, ix2 = max(0, int(x1 * w)), min(w, int(x2 * w))
    if iy2 > iy1 and ix2 > ix1:
        img[:, iy1:iy2, ix1:ix2] = fill_rgb.view(3, 1, 1)


def _sample_occluder_mask(
    h: int,
    w: int,
    y1: float,
    y2: float,
    x1: float,
    x2: float,
    shape: str,
    device: torch.device,
) -> torch.Tensor:
    """Build a (H, W) boolean occluder mask for 'box', 'ellipse', 'rounded_mask', or 'diagonal'."""
    iy1, iy2 = max(0, int(round(y1 * h))), min(h, int(round(y2 * h)))
    ix1, ix2 = max(0, int(round(x1 * w))), min(w, int(round(x2 * w)))
    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    if iy2 <= iy1 or ix2 <= ix1:
        return mask

    if shape == "box":
        mask[iy1:iy2, ix1:ix2] = True
        return mask

    ys = torch.linspace(0.0, 1.0, h, device=device).view(h, 1)
    xs = torch.linspace(0.0, 1.0, w, device=device).view(1, w)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx = max(0.5 * (x2 - x1), 1e-3)
    ry = max(0.5 * (y2 - y1), 1e-3)

    if shape == "ellipse":
        return (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2) <= 1.0

    if shape == "rounded_mask":
        # Gently tented upper edge simulating medical mask bridge + curved cheek bounds
        top_curve = y1 + 0.06 * ((xs - cx) / rx).abs().clamp(max=1.5)
        in_x = (xs >= x1) & (xs <= x2)
        in_y = (ys >= top_curve) & (ys <= y2)
        return in_x & in_y

    # 'diagonal': slanted hand/forearm/scarf/hair band across region
    angle = float(torch.empty(1, device=device).uniform_(-1.1, 1.1).item())
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dist = torch.abs((xs - cx) * cos_a + (ys - cy) * sin_a)
    half_band = float(torch.empty(1, device=device).uniform_(0.11, 0.20).item())
    pad_box = (xs >= max(0.0, x1 - 0.06)) & (xs <= min(1.0, x2 + 0.06)) & (ys >= max(0.0, y1 - 0.06)) & (ys <= min(1.0, y2 + 0.06))
    return (dist <= half_band) & pad_box


class CrossModalOcclusionSimulator:
    """Applies paired RGB and/or landmark occlusions and returns per-region targets."""

    def __init__(
        self,
        tau_err: float = 0.08,
        p_corrupt: float = 0.60,
        occ_style: str = "solid",
        norm_mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
        norm_std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
    ) -> None:
        if occ_style not in ("solid", "mixed", "textured"):
            raise ValueError(f"Unsupported occ_style: {occ_style}")
        self.tau_err = tau_err
        self.p_corrupt = p_corrupt
        self.occ_style = occ_style
        self.mean = torch.tensor(norm_mean).view(3, 1, 1)
        self.std = torch.tensor(norm_std).view(3, 1, 1)

    def _random_patch_color(self, device: torch.device, dark_bias: bool = False) -> torch.Tensor:
        if dark_bias:
            raw = torch.empty(3, device=device).uniform_(0.02, 0.18)
        else:
            palette = [
                torch.tensor([0.55, 0.78, 0.90], device=device),  # mask blue
                torch.tensor([0.90, 0.91, 0.93], device=device),  # mask white
                torch.tensor([0.10, 0.10, 0.12], device=device),  # black mask/occluder
                torch.tensor([0.65, 0.50, 0.40], device=device),  # hand/skin neutral
            ]
            idx = int(torch.randint(0, len(palette), (1,)).item())
            raw = (palette[idx] + torch.empty(3, device=device).uniform_(-0.08, 0.08)).clamp(0.0, 1.0)
        mean = self.mean.to(device).squeeze()
        std = self.std.to(device).squeeze()
        return (raw - mean) / std

    def _sample_cutpaste_patch(self, images: torch.Tensor, idx: int) -> torch.Tensor:
        """Extract a rotated/rescaled off-region crop from another image in the batch."""
        b, _, h, w = images.shape
        device = images.device
        donor_idx = (idx + int(torch.randint(1, b, (1,)).item())) % b
        donor = images[donor_idx].float()

        ch = int(torch.randint(max(24, h // 4), max(32, (h * 3) // 5) + 1, (1,)).item())
        cw = int(torch.randint(max(24, w // 4), max(32, (w * 3) // 5) + 1, (1,)).item())
        top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())

        crop = donor[:, top : top + ch, left : left + cw]
        k_rot = int(torch.randint(1, 4, (1,)).item())
        crop = torch.rot90(crop, k=k_rot, dims=(1, 2))
        if torch.rand(1, device=device).item() < 0.5:
            crop = torch.flip(crop, dims=[2])

        patch = F.interpolate(crop.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
        mean = self.mean.to(device=device, dtype=torch.float32)
        std = self.std.to(device=device, dtype=torch.float32)
        raw = (patch * std + mean).clamp(0.0, 1.0)
        gain = torch.empty((3, 1, 1), device=device).uniform_(0.78, 1.22)
        raw = (raw * gain).clamp(0.0, 1.0)
        return ((raw - mean) / std).to(images.dtype)

    def _sample_gradient_patch(self, h: int, w: int, device: torch.device, dtype: torch.dtype, dark_bias: bool) -> torch.Tensor:
        """Generate directional shaded + low-frequency fabric/glare texture patch."""
        base = self._random_patch_color(device, dark_bias=dark_bias).float()
        mean = self.mean.to(device=device, dtype=torch.float32)
        std = self.std.to(device=device, dtype=torch.float32)
        base_raw = (base.view(3, 1, 1) * std + mean).clamp(0.0, 1.0)

        gx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, w)
        gy = torch.linspace(-1.0, 1.0, h, device=device).view(1, h, 1)
        wx = float(torch.empty(1, device=device).uniform_(-0.22, 0.22).item())
        wy = float(torch.empty(1, device=device).uniform_(-0.22, 0.22).item())
        low_freq = F.interpolate(
            torch.randn((1, 1, 8, 8), device=device) * 0.10,
            size=(h, w), mode="bilinear", align_corners=False,
        ).squeeze(0)
        delta = wx * gx + wy * gy + low_freq
        if dark_bias and torch.rand(1, device=device).item() < 0.6:
            # Subtle specular highlight band mimicking reflective sunglasses lenses
            glare = torch.exp(-((gx - 0.35 * gy) ** 2) / 0.04) * 0.22
            delta = delta + glare

        raw = (base_raw + delta).clamp(0.0, 1.0)
        return ((raw - mean) / std).to(dtype)

    def _sample_blur_patch(self, img_slice: torch.Tensor) -> torch.Tensor:
        """Destroy fine facial detail via strong downsample-upsample blur."""
        _, h, w = img_slice.shape
        low = F.interpolate(img_slice.float().unsqueeze(0), size=(max(8, h // 12), max(8, w // 12)), mode="area")
        blurred = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
        return blurred.to(img_slice.dtype)

    def _choose_shape_and_patch(
        self,
        images: torch.Tensor,
        idx: int,
        chosen: str,
    ) -> Tuple[str, torch.Tensor]:
        _, _, h, w = images.shape
        device = images.device
        dark_bias = chosen == "sunglasses"

        if self.occ_style == "solid":
            fill = self._random_patch_color(device, dark_bias=dark_bias).to(images.dtype)
            return "box", fill.view(3, 1, 1).expand(3, h, w)

        if self.occ_style == "mixed" and float(torch.rand(1, device=device).item()) < 0.20:
            fill = self._random_patch_color(device, dark_bias=dark_bias).to(images.dtype)
            return "box", fill.view(3, 1, 1).expand(3, h, w)

        sr = float(torch.rand(1, device=device).item())
        if chosen == "mask":
            shape = "rounded_mask" if sr < 0.45 else ("box" if sr < 0.80 else "diagonal")
        elif chosen == "sunglasses":
            shape = "ellipse" if sr < 0.50 else ("box" if sr < 0.85 else "diagonal")
        else:
            shape = "box" if sr < 0.34 else ("ellipse" if sr < 0.67 else "diagonal")

        r = float(torch.rand(1, device=device).item())
        if images.shape[0] >= 2 and r < 0.50:
            patch = self._sample_cutpaste_patch(images, idx)
        elif r < 0.82:
            patch = self._sample_gradient_patch(h, w, device, images.dtype, dark_bias=dark_bias)
        else:
            patch = self._sample_blur_patch(images[idx])
        return shape, patch

    def __call__(
        self,
        images: torch.Tensor,
        landmarks: torch.Tensor,
        mode: str = "random",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Corrupt batch and compute per-region ground-truth reliability r_target ∈ [0, 1]^4."""
        device = images.device
        b, _, h, w = images.shape
        aug_img = images.clone()
        aug_lm = landmarks.clone()
        clean_lm = landmarks
        pt_vis = landmarks[:, :, 5].clone()

        for i in range(b):
            if landmarks[i, :, 5].mean() < 0.5:
                continue

            chosen = mode
            if chosen == "random":
                if torch.rand(1).item() > self.p_corrupt:
                    continue
                r = float(torch.rand(1).item())
                if r < 0.32:
                    chosen = "mask"
                elif r < 0.56:
                    chosen = "sunglasses"
                elif r < 0.80:
                    chosen = "region_block"
                else:
                    chosen = "geom_drift"

            if chosen == "clean":
                continue

            pts_xy = landmarks[i, :, :2]

            if chosen in ("mask", "sunglasses", "region_block"):
                if chosen == "mask":
                    reg_pts = pts_xy[REGION_INDICES["mouth"]]
                    jaw_lower = pts_xy[REGION_INDICES["jaw"]]
                    low_mask = jaw_lower[:, 1] >= (reg_pts[:, 1].min() - 0.05)
                    span_pts = torch.cat([reg_pts, jaw_lower[low_mask]], dim=0) if low_mask.any() else reg_pts
                    x1 = max(0.0, float(span_pts[:, 0].min().item() - 0.04))
                    x2 = min(1.0, float(span_pts[:, 0].max().item() + 0.04))
                    y1 = max(0.0, float(reg_pts[:, 1].min().item() - 0.05))
                    y2 = min(1.0, max(float(reg_pts[:, 1].max().item()), float(pts_xy[8, 1].item())) + 0.05)
                elif chosen == "sunglasses":
                    eye_pts = pts_xy[36:48]
                    y1 = max(0.0, float(eye_pts[:, 1].min().item() - 0.05))
                    y2 = min(1.0, float(eye_pts[:, 1].max().item() + 0.06))
                    x1 = max(0.0, float(eye_pts[:, 0].min().item() - 0.06))
                    x2 = min(1.0, float(eye_pts[:, 0].max().item() + 0.06))
                else:
                    reg_name = REGION_ORDER[int(torch.randint(0, 4, (1,)).item())]
                    rpts = pts_xy[REGION_INDICES[reg_name]]
                    cx = float(rpts[:, 0].mean().item())
                    cy = float(rpts[:, 1].mean().item())
                    hw = float(torch.empty(1).uniform_(0.12, 0.22).item())
                    hh = float(torch.empty(1).uniform_(0.10, 0.18).item())
                    x1, x2 = max(0.0, cx - hw), min(1.0, cx + hw)
                    y1, y2 = max(0.0, cy - hh), min(1.0, cy + hh)

                shape, patch_full = self._choose_shape_and_patch(images, i, chosen)
                if shape == "box":
                    iy1, iy2 = max(0, int(y1 * h)), min(h, int(y2 * h))
                    ix1, ix2 = max(0, int(x1 * w)), min(w, int(x2 * w))
                    if iy2 > iy1 and ix2 > ix1:
                        aug_img[i, :, iy1:iy2, ix1:ix2] = patch_full[:, iy1:iy2, ix1:ix2]
                    inside = (
                        (pts_xy[:, 0] >= x1) & (pts_xy[:, 0] <= x2) &
                        (pts_xy[:, 1] >= y1) & (pts_xy[:, 1] <= y2)
                    )
                else:
                    mask_2d = _sample_occluder_mask(h, w, y1, y2, x1, x2, shape, device)
                    aug_img[i, :, mask_2d] = patch_full[:, mask_2d]
                    py = (pts_xy[:, 1] * (h - 1)).round().long().clamp(0, h - 1)
                    px = (pts_xy[:, 0] * (w - 1)).round().long().clamp(0, w - 1)
                    inside = mask_2d[py, px]

                pt_vis[i, inside] = 0.0
                if torch.rand(1).item() < 0.5 and inside.any():
                    sigma = float(torch.empty(1).uniform_(0.02, 0.07).item())
                    aug_lm[i, inside, :4] = (
                        aug_lm[i, inside, :4] + torch.randn_like(aug_lm[i, inside, :4]) * sigma
                    ).clamp(0.0, 1.0)

            elif chosen == "geom_drift":
                reg_name = REGION_ORDER[int(torch.randint(0, 4, (1,)).item())]
                idx_r = REGION_INDICES[reg_name]
                if torch.rand(1).item() < 0.5:
                    shift = torch.empty((1, 2), device=device).uniform_(-0.18, 0.18)
                    aug_lm[i, idx_r, 0:2] = (aug_lm[i, idx_r, 0:2] + shift).clamp(0.0, 1.0)
                    aug_lm[i, idx_r, 2:4] = (aug_lm[i, idx_r, 2:4] + shift).clamp(0.0, 1.0)
                else:
                    sigma = float(torch.empty(1).uniform_(0.05, 0.14).item())
                    aug_lm[i, idx_r, :4] = (
                        aug_lm[i, idx_r, :4] + torch.randn_like(aug_lm[i, idx_r, :4]) * sigma
                    ).clamp(0.0, 1.0)

        eye_dist = torch.norm(clean_lm[:, 36:42, :2].mean(dim=1) - clean_lm[:, 42:48, :2].mean(dim=1), dim=-1).clamp(min=0.04)
        coord_err = torch.norm(aug_lm[:, :, :2] - clean_lm[:, :, :2], dim=-1) / eye_dist.unsqueeze(1)
        geom_rel = torch.exp(-coord_err / self.tau_err)

        pt_rel = pt_vis * geom_rel
        reg_targets = [pt_rel[:, REGION_INDICES[name]].mean(dim=1) for name in REGION_ORDER]
        r_target = torch.stack(reg_targets, dim=1).clamp(0.0, 1.0)
        return aug_img, aug_lm, r_target
