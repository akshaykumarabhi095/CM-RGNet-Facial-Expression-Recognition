"""Pure-PyTorch OpenAI CLIP ViT-B/16 backbone compatible with FaRL-LAIONFace20M checkpoints.

Avoids external clip/open_clip runtime dependencies while loading official
FaRL-Base-Patch16-LAIONFace20M-ep64.pth 'visual.*' weights directly.
Outputs both global CLS embeddings and 14x14 spatial patch maps for grid_sample.
"""

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Per-sample stochastic depth regularization applied only during training."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        # ResidualAttentionBlock uses sequence-first shape (L, B, C); scale along batch dim=1
        shape = (1, x.shape[1], 1) if x.ndim == 3 else (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x * rand / keep


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """Exact OpenAI CLIP Transformer block layout for state_dict parity."""

    def __init__(self, d_model: int = 768, n_head: int = 12, drop_path: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict([
                ("c_fc", nn.Linear(d_model, d_model * 4)),
                ("gelu", QuickGELU()),
                ("c_proj", nn.Linear(d_model * 4, d_model)),
            ])
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.ln_1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.ln_2(x)))
        return x


class CLIPTransformer(nn.Module):
    def __init__(self, width: int = 768, layers: int = 12, heads: int = 12, drop_path_rate: float = 0.0) -> None:
        super().__init__()
        rates = [drop_path_rate * i / max(layers - 1, 1) for i in range(layers)]
        self.resblocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, drop_path=rates[i]) for i in range(layers)]
        )

    def forward(self, x: torch.Tensor, tap_indices: Tuple[int, ...] = (3, 7, 11)) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        taps: List[torch.Tensor] = []
        tap_set = set(tap_indices)
        for idx, block in enumerate(self.resblocks):
            x = block(x)
            if idx in tap_set:
                taps.append(x)
        return x, taps


class CLIPVisionTransformerB16(nn.Module):
    """Exact CLIP ViT-B/16 visual module parameter structure."""

    def __init__(
        self,
        input_resolution: int = 224,
        patch_size: int = 16,
        width: int = 768,
        layers: int = 12,
        heads: int = 12,
        output_dim: int = 512,
        drop_path_rate: float = 0.12,
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        grid = input_resolution // patch_size
        self.positional_embedding = nn.Parameter(scale * torch.randn(grid * grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = CLIPTransformer(width=width, layers=layers, heads=heads, drop_path_rate=drop_path_rate)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return (cls_embedding [B, 768], multi-layer patch_grids list of [B, 768, 14, 14])."""
        b = x.shape[0]
        x = self.conv1(x)  # (B, 768, 14, 14)
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(b, x.shape[1], -1).permute(0, 2, 1)  # (B, 196, 768)

        cls = self.class_embedding.to(x.dtype).view(1, 1, -1).expand(b, 1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 197, 768)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x, taps = self.transformer(x.permute(1, 0, 2), tap_indices=(3, 7, 11))
        x = x.permute(1, 0, 2)  # (B, 197, 768)
        cls_feat = self.ln_post(x[:, 0, :])
        patch_grids = [
            t.permute(1, 0, 2)[:, 1:, :].transpose(1, 2).contiguous().reshape(b, x.shape[2], gh, gw)
            for t in taps
        ]
        return cls_feat, patch_grids


class FaRLVisualBackbone(nn.Module):
    """FaRL ViT-B/16 face representation backbone with 256-dim global & multi-layer spatial heads."""

    def __init__(
        self,
        proj_dim: int = 256,
        weights_path: Optional[str] = None,
        unfreeze_last_n_blocks: int = 12,
        drop_path_rate: float = 0.12,
    ) -> None:
        super().__init__()
        self.visual = CLIPVisionTransformerB16(drop_path_rate=drop_path_rate)
        self.proj_dim = proj_dim
        self.unfreeze_last_n_blocks = unfreeze_last_n_blocks

        self.cls_proj = nn.Sequential(
            nn.Linear(768, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.tap_norms = nn.ModuleList([nn.LayerNorm(768) for _ in range(3)])
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(768 * 3, proj_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
        )
        # Attentive pooling over 14x14 spatial patch tokens so even image-only mode extracts local expression cues
        self.patch_attn = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.global_fusion = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        if weights_path:
            self.load_farl_checkpoint(weights_path)
        self.configure_trainable_layers(unfreeze_last_n_blocks)

    def load_farl_checkpoint(self, weights_path: str) -> Dict[str, int]:
        """Load FaRL-Base-Patch16-LAIONFace20M checkpoint into self.visual."""
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"FaRL checkpoint not found: {path}")

        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        except RuntimeError:
            ckpt = torch.jit.load(str(path), map_location="cpu")

        if not isinstance(ckpt, dict) and hasattr(ckpt, "state_dict"):
            ckpt = ckpt.state_dict()
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model" in ckpt:
            ckpt = ckpt["model"]

        # Full CLIP checkpoints contain both visual.* (768-dim) and text transformer.* (512-dim).
        # Never match bare unprefixed keys when visual.* keys exist, and verify exact shape parity.
        has_visual_prefix = any(
            isinstance(k, str) and (k.startswith("visual.") or k.startswith("module.visual."))
            for k in ckpt.keys()
        )
        target_sd = self.visual.state_dict()
        visual_sd = {}
        for k, v in ckpt.items():
            if not isinstance(v, torch.Tensor):
                continue
            target_key = None
            if k.startswith("visual."):
                target_key = k[len("visual."):]
            elif k.startswith("module.visual."):
                target_key = k[len("module.visual."):]
            elif not has_visual_prefix and k in target_sd:
                target_key = k

            if target_key is not None and target_key in target_sd:
                if tuple(v.shape) == tuple(target_sd[target_key].shape):
                    visual_sd[target_key] = v.float()

        missing, unexpected = self.visual.load_state_dict(visual_sd, strict=False)
        critical_missing = [k for k in missing if k != "proj"]
        if critical_missing:
            raise RuntimeError(
                f"Missing critical FaRL visual keys: {critical_missing[:10]} (total {len(critical_missing)})"
            )
        print(f"[FaRL] Loaded {len(visual_sd)} visual tensors from {path.name} (ignored={len(unexpected)})")
        return {"loaded_visual_keys": len(visual_sd), "ignored_keys": len(unexpected)}

    def configure_trainable_layers(self, unfreeze_last_n_blocks: int) -> None:
        """Freeze ViT stem & early blocks unless unfreeze_last_n_blocks >= total layers."""
        for p in self.visual.parameters():
            p.requires_grad = False
        total = len(self.visual.transformer.resblocks)
        if unfreeze_last_n_blocks >= total:
            for name, p in self.visual.named_parameters():
                if name != "proj":
                    p.requires_grad = True
        elif unfreeze_last_n_blocks > 0:
            for idx in range(max(0, total - unfreeze_last_n_blocks), total):
                for p in self.visual.transformer.resblocks[idx].parameters():
                    p.requires_grad = True
            for p in self.visual.ln_post.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (f_global [B, 256], F_spatial [B, 256, 14, 14], vis_tokens [B, 196, 256])."""
        cls_raw, patch_grids = self.visual.forward_tokens(x)
        normed_taps = [
            norm(g.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
            for norm, g in zip(self.tap_norms, patch_grids)
        ]
        f_spatial = self.spatial_proj(torch.cat(normed_taps, dim=1))
        vis_tokens = f_spatial.flatten(2).transpose(1, 2)  # (B, 196, 256)
        attn_w = torch.softmax(self.patch_attn(vis_tokens), dim=1)
        f_patch_pool = (vis_tokens * attn_w).sum(dim=1)
        f_global = self.global_fusion(torch.cat([self.cls_proj(cls_raw), f_patch_pool], dim=-1))
        return f_global, f_spatial, vis_tokens
