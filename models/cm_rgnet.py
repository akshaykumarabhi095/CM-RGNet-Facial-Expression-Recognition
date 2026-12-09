"""FaRL-CMRGNet: Cross-Modal Region-Gated Facial Expression Network."""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.anchor_gat import AnchorLandmarkEncoder
from models.cross_modal_gate import CrossModalRegionGate
from models.farl_backbone import FaRLVisualBackbone
from models.hybrid_backbone import FaRLIResNetHybridBackbone


class CosineClassifier(nn.Module):
    """L2-normalized cosine similarity classifier with learnable inverse temperature tau."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 256, num_classes: int = 7, tau_init: float = 16.0, dropout: float = 0.25) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.weight = nn.Parameter(torch.empty(num_classes, hidden_dim))
        nn.init.xavier_uniform_(self.weight)
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.normalize(self.head(x), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        tau = self.tau.clamp(1.0, 64.0)
        return tau * (feat @ w.t())


class FaRLCMRGNet(nn.Module):
    """Unified visual + cross-modal region-gated geometric expression model."""

    def __init__(
        self,
        num_classes: int = 7,
        proj_dim: int = 256,
        gat_hidden_dim: int = 128,
        gat_heads: int = 4,
        gat_dropout: float = 0.20,
        weights_path: Optional[str] = None,
        unfreeze_last_n_blocks: int = 12,
        drop_path_rate: float = 0.12,
        backbone_type: str = "farl_vit_b16",
        cnn_weights_path: Optional[str] = None,
        freeze_cnn_stem: bool = False,
        detach_gate: bool = True,
        use_visual_gate: bool = True,
        cosine_tau_init: float = 16.0,
        image_only: bool = False,
    ) -> None:
        super().__init__()
        self.image_only = image_only
        self.proj_dim = proj_dim
        self.backbone_type = backbone_type
        self._backbone_frozen = False

        if backbone_type == "farl_iresnet50_hybrid":
            self.backbone = FaRLIResNetHybridBackbone(
                proj_dim=proj_dim,
                farl_weights_path=weights_path,
                cnn_weights_path=cnn_weights_path,
                unfreeze_last_n_blocks=unfreeze_last_n_blocks,
                drop_path_rate=drop_path_rate,
                freeze_cnn_stem=freeze_cnn_stem,
            )
        elif backbone_type == "farl_vit_b16":
            self.backbone = FaRLVisualBackbone(
                proj_dim=proj_dim,
                weights_path=weights_path,
                unfreeze_last_n_blocks=unfreeze_last_n_blocks,
                drop_path_rate=drop_path_rate,
            )
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

        if image_only:
            self.classifier = CosineClassifier(
                in_dim=proj_dim, hidden_dim=256, num_classes=num_classes, tau_init=cosine_tau_init
            )
            self.supcon_proj = nn.Sequential(
                nn.Linear(proj_dim, 256),
                nn.GELU(),
                nn.Linear(256, 128),
            )
            return

        self.landmark_encoder = AnchorLandmarkEncoder(
            node_in_dim=4,
            edge_dim=4,
            hidden_dim=gat_hidden_dim,
            out_dim=proj_dim,
            heads=gat_heads,
            dropout=gat_dropout,
        )
        self.gate_module = CrossModalRegionGate(
            dim=proj_dim, detach_gate=detach_gate, use_visual_gate=use_visual_gate
        )

        # Region-level Cross-Attention: 4 gated region queries attend to 196 FaRL spatial tokens
        self.cross_attn = nn.MultiheadAttention(proj_dim, num_heads=4, dropout=0.1, batch_first=True)
        self.ca_norm = nn.LayerNorm(proj_dim)

        self.landmark_bypass_proj = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.lm_fuse_proj = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.res_scale = nn.Parameter(torch.full((proj_dim,), 0.25))
        self.lm_aux_classifier = CosineClassifier(
            in_dim=proj_dim, hidden_dim=256, num_classes=num_classes, tau_init=cosine_tau_init
        )
        self.classifier = CosineClassifier(
            in_dim=proj_dim, hidden_dim=256, num_classes=num_classes, tau_init=cosine_tau_init
        )
        self.supcon_proj = nn.Sequential(
            nn.Linear(proj_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

    def train(self, mode: bool = True) -> "FaRLCMRGNet":
        super().train(mode)
        if getattr(self, "_backbone_frozen", False):
            self.backbone.eval()
        return self

    def freeze_backbone_all(self) -> None:
        """Freeze entire visual backbone including BatchNorm stats (used in Stage 1)."""
        self._backbone_frozen = True
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone_stage2(self, unfreeze_last_n_blocks: int = 12) -> None:
        """Restore Stage 2 visual trainability."""
        self._backbone_frozen = False
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.backbone.configure_trainable_layers(unfreeze_last_n_blocks)
        self.backbone.train(self.training)

    def forward(
        self,
        images: torch.Tensor,
        landmarks: Optional[torch.Tensor] = None,
        force_gate: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        f_img, f_spatial, vis_tokens = self.backbone(images)

        if self.image_only:
            logits = self.classifier(f_img)
            z_sc = F.normalize(self.supcon_proj(f_img), dim=-1)
            return {"logits": logits, "supcon_emb": z_sc, "fused": f_img}

        if landmarks is None:
            raise ValueError("landmarks tensor is required unless image_only=True")

        h_nodes = self.landmark_encoder(landmarks)  # (B, 68, 256)
        r_hat, g_used, g_nodes, gate_extras = self.gate_module(
            h_nodes, f_spatial, landmarks, force_gate=force_gate
        )

        # Gated region tokens [B, 4, D]
        reg_tokens = gate_extras["region_tokens"] * g_used.unsqueeze(-1)
        ca_out, _ = self.cross_attn(query=reg_tokens, key=vis_tokens, value=vis_tokens, need_weights=False)
        ca_out = self.ca_norm(ca_out + reg_tokens)

        # Gate-weighted summary of cross-attention and gated landmark nodes (zero when g=0)
        g_f = g_used.float()
        has_any_f = (g_f.max(dim=1, keepdim=True).values > 1e-6).to(torch.float32)
        g_sum = g_f.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1)
        ca_weights = ((g_f / g_sum) * has_any_f).to(ca_out.dtype).unsqueeze(-1)
        f_ca = (ca_out * ca_weights).sum(dim=1)  # (B, 256)

        gn_f = g_nodes.float()
        g_node_sum = gn_f.sum(dim=1, keepdim=True).clamp(min=1e-6)
        node_weights = ((gn_f / g_node_sum) * has_any_f).to(h_nodes.dtype).unsqueeze(-1)
        h_lm_pooled = (h_nodes * node_weights).sum(dim=1)
        has_any = has_any_f.to(f_img.dtype)
        f_lm_bypass = self.landmark_bypass_proj(h_lm_pooled) * has_any

        # Residual gated fusion: when all 4 gates == 0, delta_lm vanishes so f_fused == f_img exactly
        delta_lm = self.lm_fuse_proj(torch.cat([f_ca, f_lm_bypass], dim=-1)) * has_any
        f_fused = f_img + self.res_scale.to(delta_lm.dtype) * delta_lm
        logits = self.classifier(f_fused)
        lm_aux_logits = self.lm_aux_classifier(delta_lm)
        z_sc = F.normalize(self.supcon_proj(f_fused), dim=-1)

        return {
            "logits": logits,
            "lm_aux_logits": lm_aux_logits,
            "r_hat": r_hat,
            "g_raw": gate_extras["g_raw"],
            "g_used": g_used,
            "supcon_emb": z_sc,
            "fused": f_fused,
        }
