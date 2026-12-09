"""Dual-stream FaRL ViT-B/16 + InsightFace IResNet-50 FPN visual backbone."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.farl_backbone import FaRLVisualBackbone
from models.iresnet_fpn import IResNet50FPN


class FaRLIResNetHybridBackbone(nn.Module):
    """Fuses FaRL ViT-B/16 (global + 14x14 semantics) with IResNet-50 (28x28 identity/AU FPN).

    Outputs identical 3-tuple contract as FaRLVisualBackbone with a 4x denser
    28x28 spatial grid for sharp grid_sample reliability verification and cross-attention.
    """

    def __init__(
        self,
        proj_dim: int = 256,
        farl_weights_path: Optional[str] = None,
        cnn_weights_path: Optional[str] = None,
        unfreeze_last_n_blocks: int = 12,
        drop_path_rate: float = 0.12,
        freeze_cnn_stem: bool = False,
    ) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.farl = FaRLVisualBackbone(
            proj_dim=proj_dim,
            weights_path=farl_weights_path,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
            drop_path_rate=drop_path_rate,
        )
        self.cnn = IResNet50FPN(
            proj_dim=proj_dim,
            weights_path=cnn_weights_path,
            freeze_stem=freeze_cnn_stem,
        )
        self.visual = self.farl.visual  # Expose ViT block structure for layer-wise LR decay

        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(proj_dim * 2, proj_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
            nn.Conv2d(proj_dim, proj_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, proj_dim),
            nn.GELU(),
        )
        self.hybrid_patch_attn = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.hybrid_global_fusion = nn.Sequential(
            nn.Linear(proj_dim * 3, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

    def configure_trainable_layers(self, unfreeze_last_n_blocks: int) -> None:
        self.farl.configure_trainable_layers(unfreeze_last_n_blocks)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (f_global [B, 256], f_spatial_28 [B, 256, 28, 28], vis_tokens [B, 784, 256])."""
        f_vit_global, f_vit_spatial_14, _ = self.farl(x)
        f_cnn_global, f_cnn_spatial_28 = self.cnn(x)

        vit_up_28 = F.interpolate(
            f_vit_spatial_14, size=f_cnn_spatial_28.shape[-2:], mode="bilinear", align_corners=False
        )
        f_spatial_28 = self.spatial_fusion(torch.cat([f_cnn_spatial_28, vit_up_28], dim=1))
        vis_tokens = f_spatial_28.flatten(2).transpose(1, 2)  # (B, 784, 256)

        attn_w = torch.softmax(self.hybrid_patch_attn(vis_tokens), dim=1)
        f_patch_pool = (vis_tokens * attn_w).sum(dim=1)
        f_global = self.hybrid_global_fusion(torch.cat([f_vit_global, f_cnn_global, f_patch_pool], dim=-1))
        return f_global, f_spatial_28, vis_tokens
