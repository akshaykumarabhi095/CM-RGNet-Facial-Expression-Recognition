"""Cross-Modal Local Visual-Landmark Reliability Gate (4 Disjoint Regions).

Samples FaRL 14x14 visual features directly at each landmark's image coordinate
via grid_sample, compares visual appearance vs geometric landmark encoding across
4 anatomical regions [jaw, brows, eyes_nose, mouth], and predicts isolated gates.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.landmark_mapping import REGION_INDICES, REGION_ORDER


class CrossModalRegionGate(nn.Module):
    """Predicts [g_jaw, g_brows, g_eyes_nose, g_mouth] ∈ [0, 1]^4 from visual+geom agreement."""

    def __init__(self, dim: int = 256, detach_gate: bool = True, use_visual_gate: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.detach_gate = detach_gate
        self.use_visual_gate = use_visual_gate

        self.geom_cmp_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.vis_cmp_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.region_emb = nn.Parameter(torch.randn(len(REGION_ORDER), 32) * 0.02)

        # Per-region inputs: [z_geom, z_vis, |cmp_g - cmp_v|, cmp_g * cmp_v, valid_frac, region_emb]
        in_dim = dim * 4 + 1 + 32
        self.region_mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def sample_visual_at_landmarks(
        self, f_spatial: torch.Tensor, landmarks: torch.Tensor, detach_visual: bool = True
    ) -> torch.Tensor:
        """Sample (B, 68, D) local visual patch descriptors at landmark image coords."""
        src = f_spatial.detach() if detach_visual else f_spatial
        # Convert [0, 1] full-image (x_img, y_img) -> grid_sample [-1, 1]
        grid = landmarks[:, :, :2] * 2.0 - 1.0  # (B, 68, 2)
        grid = grid.unsqueeze(2).to(src.dtype)  # (B, 68, 1, 2)
        sampled = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.squeeze(-1).transpose(1, 2)  # (B, 68, D)

    def forward(
        self,
        h_nodes: torch.Tensor,
        f_spatial: torch.Tensor,
        landmarks: torch.Tensor,
        force_gate: str | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute region reliability r_hat (B, 4), gate g (B, 4), node weights g_nodes (B, 68)."""
        b = h_nodes.shape[0]
        if self.use_visual_gate:
            v_lm = self.sample_visual_at_landmarks(f_spatial, landmarks, detach_visual=True)
        else:
            v_lm = torch.zeros_like(h_nodes)
        valid_pts = landmarks[:, :, 5]  # (B, 68)

        r_scores = []
        reg_geom_tokens = []
        region_valid_masks = []

        for reg_idx, reg_name in enumerate(REGION_ORDER):
            idx = REGION_INDICES[reg_name]
            z_g = h_nodes[:, idx, :].mean(dim=1)  # (B, D)
            z_v = v_lm[:, idx, :].mean(dim=1)     # (B, D)
            v_frac = valid_pts[:, idx].mean(dim=1, keepdim=True)  # (B, 1)

            cg = F.normalize(self.geom_cmp_proj(z_g), dim=-1)
            if self.use_visual_gate:
                cv = F.normalize(self.vis_cmp_proj(z_v), dim=-1)
                diff_gv = torch.abs(cg - cv)
                prod_gv = cg * cv
            else:
                diff_gv = torch.zeros_like(cg)
                prod_gv = torch.zeros_like(cg)

            reg_id = self.region_emb[reg_idx].to(z_g.dtype).unsqueeze(0).expand(b, -1)
            pair_feat = torch.cat([z_g, z_v, diff_gv, prod_gv, v_frac, reg_id], dim=-1)

            r_k = torch.sigmoid(self.region_mlp(pair_feat)).squeeze(-1)  # (B,)
            # Hard-zero unextracted fallback regions (where MediaPipe detected no face)
            has_valid = (v_frac.squeeze(-1) >= 0.5).to(r_k.dtype)
            r_k = r_k * has_valid

            r_scores.append(r_k)
            reg_geom_tokens.append(z_g)
            region_valid_masks.append(has_valid)

        r_hat = torch.stack(r_scores, dim=1)  # (B, 4)
        g_raw = r_hat ** 2

        if force_gate == "ones":
            g_used = torch.ones_like(g_raw)
        elif force_gate == "zeros":
            g_used = torch.zeros_like(g_raw)
        else:
            g_used = g_raw.detach() if self.detach_gate else g_raw

        # Scatter 4 region gates back to 68 individual node weights (B, 68)
        g_nodes = torch.zeros((b, 68), device=h_nodes.device, dtype=g_used.dtype)
        for k, reg_name in enumerate(REGION_ORDER):
            idx = REGION_INDICES[reg_name]
            g_nodes[:, idx] = g_used[:, k : k + 1]

        reg_tokens = torch.stack(reg_geom_tokens, dim=1)  # (B, 4, D)
        extras = {
            "r_hat": r_hat,
            "g_raw": g_raw,
            "g_used": g_used,
            "region_tokens": reg_tokens,
        }
        return r_hat, g_used, g_nodes, extras
