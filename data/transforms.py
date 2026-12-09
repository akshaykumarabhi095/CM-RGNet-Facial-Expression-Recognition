"""Synchronized image + dual-coordinate (68, 6) landmark augmentations."""

import math
import random
from typing import Tuple
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


class PhotometricRandAugment:
    """Non-geometric photometric RandAugment safe for exact pixel-landmark correspondence."""

    def __init__(self, num_ops: int = 2, magnitude: int = 7) -> None:
        self.num_ops = num_ops
        m = max(1, min(10, magnitude))
        self.enhance_pos = 1.0 + (m / 10.0) * 0.65
        self.enhance_neg = max(0.35, 1.0 - (m / 10.0) * 0.65)
        self.poster_bits = max(5, 8 - int(m * 3 / 10))

    def __call__(self, img: Image.Image) -> Image.Image:
        ops = [
            lambda im: TF.autocontrast(im),
            lambda im: TF.adjust_brightness(im, self.enhance_pos),
            lambda im: TF.adjust_brightness(im, self.enhance_neg),
            lambda im: TF.adjust_contrast(im, self.enhance_pos),
            lambda im: TF.adjust_contrast(im, self.enhance_neg),
            lambda im: TF.adjust_saturation(im, self.enhance_pos),
            lambda im: TF.adjust_saturation(im, self.enhance_neg),
            lambda im: TF.adjust_sharpness(im, self.enhance_pos),
            lambda im: TF.posterize(im, self.poster_bits),
        ]
        for op in random.choices(ops, k=self.num_ops):
            img = op(img)
        return img


def _recompute_bbox_coords(landmarks: np.ndarray) -> np.ndarray:
    """Recompute tight face bbox [cols 2:4] from updated image-space [cols 0:2]."""
    out = landmarks.copy()
    x_img = np.clip(out[:, 0], 0.0, 1.0)
    y_img = np.clip(out[:, 1], 0.0, 1.0)
    out[:, 0] = x_img
    out[:, 1] = y_img
    out[:, 2] = (x_img - x_img.min()) / (x_img.max() - x_img.min() + 1e-8)
    out[:, 3] = (y_img - y_img.min()) / (y_img.max() - y_img.min() + 1e-8)
    return out


class SyncedGeometricAugment:
    """Apply synchronized random crop and small affine warp to RGB image and (68, 6) landmarks."""

    def __init__(
        self,
        image_size: int = 224,
        p_crop: float = 0.65,
        p_affine: float = 0.65,
        max_angle: float = 10.0,
        max_shift: float = 0.05,
        scale_range: Tuple[float, float] = (0.93, 1.07),
    ) -> None:
        self.image_size = image_size
        self.p_crop = p_crop
        self.p_affine = p_affine
        self.max_angle = max_angle
        self.max_shift = max_shift
        self.scale_range = scale_range

    def __call__(self, img: Image.Image, landmarks: np.ndarray) -> Tuple[Image.Image, np.ndarray]:
        w, h = img.size
        lm = landmarks.copy()
        has_valid = bool((lm[:, 5] > 0.5).any())

        # 1. Synchronized mild random resized crop (keeps face framing while preventing memorization)
        if torch.rand(1).item() < self.p_crop:
            scale = float(0.84 + torch.rand(1).item() * 0.16)  # [0.84, 1.0]
            cw = max(32, int(round(w * scale)))
            ch = max(32, int(round(h * scale)))
            top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
            left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
            img = TF.resized_crop(img, top, left, ch, cw, [self.image_size, self.image_size])
            if has_valid:
                lm[:, 0] = (lm[:, 0] * w - left) / float(cw)
                lm[:, 1] = (lm[:, 1] * h - top) / float(ch)
            w, h = self.image_size, self.image_size

        # 2. Synchronized small in-plane rotation, shift, and scale
        if torch.rand(1).item() < self.p_affine:
            angle = float((torch.rand(1).item() * 2.0 - 1.0) * self.max_angle)
            tx = int(round((torch.rand(1).item() * 2.0 - 1.0) * self.max_shift * w))
            ty = int(round((torch.rand(1).item() * 2.0 - 1.0) * self.max_shift * h))
            lo, hi = self.scale_range
            sc = float(lo + torch.rand(1).item() * (hi - lo))

            img = TF.affine(img, angle=angle, translate=[tx, ty], scale=sc, shear=[0.0, 0.0])
            if has_valid:
                rad = math.radians(angle)
                ca, sa = math.cos(rad) * sc, math.sin(rad) * sc
                cx, cy = w * 0.5, h * 0.5
                px = lm[:, 0] * w - cx
                py = lm[:, 1] * h - cy
                nx = ca * px - sa * py + cx + tx
                ny = sa * px + ca * py + cy + ty
                lm[:, 0] = nx / float(w)
                lm[:, 1] = ny / float(h)

        if has_valid:
            oob = (lm[:, 0] < 0.0) | (lm[:, 0] > 1.0) | (lm[:, 1] < 0.0) | (lm[:, 1] > 1.0)
            lm[oob, 5] = 0.0
            lm = _recompute_bbox_coords(lm)
        return img, lm
