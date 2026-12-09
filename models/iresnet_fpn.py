"""Pure-PyTorch InsightFace IResNet-50 backbone with 28x28 multi-scale FPN head.

Compatible directly with InsightFace Glint360K (`glint360k_r50.pth`) and
MS1MV3 (`ms1mv3_arcface_r50_fp16.pth`) pretrained checkpoints with zero external
insightface/onnxruntime dependencies.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class IBasicBlock(nn.Module):
    """InsightFace IResNet basic block (BN -> Conv -> BN -> PReLU -> Conv -> BN)."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-5)
        self.conv1 = _conv3x3(inplanes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-5)
        self.prelu = nn.PReLU(num_parameters=planes)
        self.conv2 = _conv3x3(planes, planes, stride=stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-5)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        return out + identity


class IResNet50(nn.Module):
    """Exact InsightFace IResNet-50 parameter layout ([3, 4, 14, 3], 112x112 -> 512)."""

    def __init__(self, layers: Tuple[int, ...] = (3, 4, 14, 3), num_features: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-5)
        self.prelu = nn.PReLU(num_parameters=64)
        self.layer1 = self._make_layer(64, layers[0], stride=2)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.bn2 = nn.BatchNorm2d(512, eps=1e-5)
        self.dropout = nn.Dropout(p=dropout, inplace=False) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(512 * 7 * 7, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-5)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes, stride=stride),
                nn.BatchNorm2d(planes, eps=1e-5),
            )
        layers: List[nn.Module] = [IBasicBlock(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(IBasicBlock(self.inplanes, planes, stride=1))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (feat_28x28 [B,128,28,28], feat_14x14 [B,256,14,14], feat_7x7 [B,512,7,7], emb_512 [B,512])."""
        x = self.prelu(self.bn1(self.conv1(x)))  # (B, 64, 112, 112)
        x1 = self.layer1(x)                       # (B, 64, 56, 56)
        x2 = self.layer2(x1)                      # (B, 128, 28, 28)
        x3 = self.layer3(x2)                      # (B, 256, 14, 14)
        x4 = self.layer4(x3)                      # (B, 512, 7, 7)
        x4_bn = self.bn2(x4)
        flat = self.dropout(torch.flatten(x4_bn, 1))
        emb = self.features(self.fc(flat))
        return x2, x3, x4_bn, emb


class IResNet50FPN(nn.Module):
    """Wraps IResNet-50 with CLIP->ArcFace input adaptation and 28x28 FPN projection."""

    def __init__(self, proj_dim: int = 256, weights_path: Optional[str] = None, freeze_stem: bool = False) -> None:
        super().__init__()
        self.net = IResNet50()
        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

        self.lat2 = nn.Conv2d(128, proj_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(256, proj_dim, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(512, proj_dim, kernel_size=1, bias=False)
        self.fpn_smooth = nn.Sequential(
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(512, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        if weights_path:
            self.load_insightface_checkpoint(weights_path)
        self.configure_trainable_layers(freeze_stem=freeze_stem)

    def load_insightface_checkpoint(self, weights_path: str) -> Dict[str, int]:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"IResNet-50 checkpoint not found: {path}")
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        elif hasattr(ckpt, "state_dict"):
            ckpt = ckpt.state_dict()

        target_sd = self.net.state_dict()
        clean_sd = {}
        for k, v in ckpt.items():
            if not isinstance(v, torch.Tensor):
                continue
            nk = k[len("module."):] if k.startswith("module.") else k
            if nk in target_sd and tuple(v.shape) == tuple(target_sd[nk].shape):
                clean_sd[nk] = v.float()

        missing, unexpected = self.net.load_state_dict(clean_sd, strict=False)
        if missing:
            raise RuntimeError(f"Missing IResNet-50 keys ({len(missing)}): {missing[:8]}")
        print(f"[IResNet-50] Loaded {len(clean_sd)} tensors from {path.name} (ignored={len(unexpected)})")
        return {"loaded": len(clean_sd), "ignored": len(unexpected)}

    def configure_trainable_layers(self, freeze_stem: bool = False) -> None:
        for p in self.net.parameters():
            p.requires_grad = True
        if freeze_stem:
            for mod in (self.net.conv1, self.net.bn1, self.net.prelu, self.net.layer1):
                for p in mod.parameters():
                    p.requires_grad = False

    def _to_arcface_112(self, x_clip: torch.Tensor) -> torch.Tensor:
        """Convert CLIP-normalized (B, 3, H, W) tensor to 112x112 [-1, 1] RGB tensor."""
        img_01 = (x_clip * self.clip_std.to(x_clip.dtype) + self.clip_mean.to(x_clip.dtype)).clamp(0.0, 1.0)
        img_112 = F.interpolate(img_01, size=(112, 112), mode="bilinear", align_corners=False)
        return (img_112 - 0.5) / 0.5

    def forward(self, x_clip: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (f_cnn_global [B, proj_dim], f_cnn_spatial_28 [B, proj_dim, 28, 28])."""
        x_arc = self._to_arcface_112(x_clip)
        f28, f14, f7, emb = self.net.forward_features(x_arc)

        p4 = F.interpolate(self.lat4(f7), size=f28.shape[-2:], mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.lat3(f14), size=f28.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f28)
        f_spatial_28 = self.fpn_smooth(p2 + p3 + p4)
        f_global = self.global_proj(emb)
        return f_global, f_spatial_28
