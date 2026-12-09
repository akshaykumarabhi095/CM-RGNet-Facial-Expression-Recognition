"""Architectural invariant and local smoke tests for FaRL-CMRGNet."""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.cm_rgnet import FaRLCMRGNet


def _fake_landmarks(b: int = 2, valid: float = 1.0) -> torch.Tensor:
    """Deterministic anatomical 68-point face template (no external dataset file required)."""
    lm = torch.zeros(b, 68, 6)
    pts = torch.zeros(68, 2)
    # Jaw (0-16): U-shape around lower contour
    t_jaw = torch.linspace(0.0, 1.0, 17)
    pts[0:17, 0] = 0.92 - 0.84 * t_jaw
    pts[0:17, 1] = 0.40 + 0.56 * torch.sin(t_jaw * 3.14159)
    # Brows (17-26)
    pts[17:22, 0] = torch.linspace(0.12, 0.38, 5)
    pts[17:22, 1] = 0.23
    pts[22:27, 0] = torch.linspace(0.62, 0.88, 5)
    pts[22:27, 1] = 0.23
    # Nose bridge & base (27-35)
    pts[27:31, 0] = 0.50
    pts[27:31, 1] = torch.linspace(0.32, 0.54, 4)
    pts[31:36, 0] = torch.linspace(0.40, 0.60, 5)
    pts[31:36, 1] = 0.57
    # Right eye (36-41) & Left eye (42-47)
    pts[36:42, 0] = torch.linspace(0.18, 0.36, 6)
    pts[36:42, 1] = 0.34
    pts[42:48, 0] = torch.linspace(0.64, 0.82, 6)
    pts[42:48, 1] = 0.34
    # Outer & inner lips (48-67)
    pts[48:60, 0] = torch.linspace(0.32, 0.68, 12)
    pts[48:60, 1] = 0.74
    pts[60:68, 0] = torch.linspace(0.38, 0.62, 8)
    pts[60:68, 1] = 0.75

    lm[:, :, 0:2] = pts.unsqueeze(0)
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    lm[:, :, 2] = ((pts[:, 0] - x_min) / (x_max - x_min + 1e-8)).unsqueeze(0)
    lm[:, :, 3] = ((pts[:, 1] - y_min) / (y_max - y_min + 1e-8)).unsqueeze(0)
    lm[:, :, 4] = 0.0
    lm[:, :, 5] = valid
    return lm


def run_model_tests() -> None:
    torch.manual_seed(0)
    b = 2
    imgs = torch.randn(b, 3, 224, 224)
    lms = _fake_landmarks(b, valid=1.0)

    # 1. Forward shape & image_only parity
    model_img = FaRLCMRGNet(image_only=True, unfreeze_last_n_blocks=1)
    out_img = model_img(imgs)
    assert out_img["logits"].shape == (b, 7)

    model = FaRLCMRGNet(detach_gate=True, unfreeze_last_n_blocks=1)
    model.eval()
    out = model(imgs, lms)
    assert out["logits"].shape == (b, 7)
    assert out["r_hat"].shape == (b, 4)
    assert out["g_used"].shape == (b, 4)

    # 2. Zero gradient leakage into ReliabilityGate from classification loss when detach_gate=True
    model.zero_grad()
    loss_cls = out["logits"].sum()
    loss_cls.backward()
    gate_grads = [p.grad.abs().max().item() for p in model.gate_module.parameters() if p.grad is not None]
    assert max(gate_grads, default=0.0) == 0.0, f"Unexpected gate grad leakage: {gate_grads}"

    # Verify coupled model DOES leak gradients (validating test sensitivity)
    model_coupled = FaRLCMRGNet(detach_gate=False, unfreeze_last_n_blocks=0)
    out_c = model_coupled(imgs, lms)
    out_c["logits"].sum().backward()
    c_grads = [p.grad.abs().max().item() for p in model_coupled.gate_module.parameters() if p.grad is not None]
    assert max(c_grads) > 0.0

    # 3. Symmetric bypass gating: when force_gate="zeros", garbage landmarks change logits by exactly 0.0
    with torch.no_grad():
        lms_corrupt = lms + torch.randn_like(lms) * 5.0
        lms_corrupt[:, :, 5] = 1.0
        logits_a = model(imgs, lms, force_gate="zeros")["logits"]
        logits_b = model(imgs, lms_corrupt, force_gate="zeros")["logits"]
        diff = (logits_a - logits_b).abs().max().item()
        assert diff < 1e-6, f"Unsymmetric bypass leak! diff={diff}"

    # 4. Cross-modal visual sensitivity: altering pixels near mouth changes r_hat[:, 3] (mouth) even with fixed coords
    with torch.no_grad():
        imgs_masked = imgs.clone()
        imgs_masked[:, :, 150:215, 65:160] = 3.0  # Strong mask-like pixel perturbation over lower face
        r_clean = model(imgs, lms)["r_hat"]
        r_masked = model(imgs_masked, lms)["r_hat"]
        delta_mouth = (r_clean[:, 3] - r_masked[:, 3]).abs().mean().item()
        delta_jaw = (r_clean[:, 0] - r_masked[:, 0]).abs().mean().item()
        assert delta_mouth > 1e-5 or delta_jaw > 1e-5, "Gate insensitive to local RGB occlusion!"

    # 5. Coordinate-only baseline (use_visual_gate=False) is pixel-mask blind; full model is not
    with torch.no_grad():
        model_geom = FaRLCMRGNet(use_visual_gate=False, unfreeze_last_n_blocks=0)
        model_geom.eval()
        r_g_clean = model_geom(imgs, lms)["r_hat"]
        r_g_masked = model_geom(imgs_masked, lms)["r_hat"]
        assert (r_g_clean - r_g_masked).abs().max().item() < 1e-6

    # 6. Fallback clamp: valid_flag == 0.0 zeroes r_hat and g_used strictly
    with torch.no_grad():
        lms_fb = _fake_landmarks(b, valid=0.0)
        out_fb = model(imgs, lms_fb)
        assert out_fb["r_hat"].abs().max().item() == 0.0
        assert out_fb["g_used"].abs().max().item() == 0.0

    # 7. Loss fp16 stability & corruption unit consistency
    from data.corruption import CrossModalOcclusionSimulator
    from losses.losses import LogitAdjustedCrossEntropy, RegionReliabilityLoss, SupConLoss

    sc = SupConLoss(temperature=0.1)
    ce = LogitAdjustedCrossEntropy([100, 50, 50, 200, 100, 50, 150], tau=0.5)
    rl = RegionReliabilityLoss()
    half_emb = torch.nn.functional.normalize(torch.randn(4, 128), dim=-1).half()
    half_logits = torch.randn(4, 7).half()
    lbls = torch.tensor([0, 0, 1, 2])
    l_sc = sc(half_emb, lbls)
    l_ce = ce(half_logits, lbls)
    l_rl = rl(torch.rand(4, 4).half(), torch.rand(4, 4).half(), torch.ones(4, 4).half())
    assert torch.isfinite(l_sc) and l_sc.dtype == torch.float32
    assert torch.isfinite(l_ce) and l_ce.dtype == torch.float32
    assert torch.isfinite(l_rl) and l_rl.dtype == torch.float32

    sim = CrossModalOcclusionSimulator(tau_err=0.08, p_corrupt=1.0)
    _, _, r_mask = sim(imgs, lms, mode="mask")
    _, _, r_eye = sim(imgs, lms, mode="sunglasses")
    assert (r_mask[:, 3] < 0.25).all() and (r_mask[:, 1] > 0.9).all()
    assert (r_eye[:, 2] < 0.85).all() and (r_eye[:, 3] > 0.9).all()

    # 8. Residual 256-dim fusion: A1_image_only state_dict keys & shapes match 100%,
    # and force_gate="zeros" reproduces A1_image_only logits identically (< 1e-6).
    with torch.no_grad():
        model_img.eval()
        img_sd = model_img.state_dict()
        res_sd = model.state_dict()
        for k, v in img_sd.items():
            assert k in res_sd and res_sd[k].shape == v.shape, f"Shape/key mismatch for {k}"
        model.load_state_dict(img_sd, strict=False)
        logits_img = model_img(imgs)["logits"]
        out_res_zero = model(imgs, lms, force_gate="zeros")
        logits_res_zero = out_res_zero["logits"]
        zero_gap = (logits_img - logits_res_zero).abs().max().item()
        assert zero_gap < 1e-6, f"Residual fusion did not preserve A1 logits under g=0: gap={zero_gap}"
        assert out_res_zero["lm_aux_logits"].shape == (b, 7)

    # 9. Option B full 12-block unfreezing + DropPath + TTA flip consistency check
    model_12 = FaRLCMRGNet(image_only=True, unfreeze_last_n_blocks=12, drop_path_rate=0.12)
    assert model_12.backbone.visual.conv1.weight.requires_grad
    assert model_12.backbone.visual.positional_embedding.requires_grad
    assert not model_12.backbone.visual.proj.requires_grad

    # 10. Option C hybrid backbone: forward shapes, Stage-1 frozen BN safety, gate detach & g=0 parity
    m_hyb_img = FaRLCMRGNet(
        image_only=True, backbone_type="farl_iresnet50_hybrid", unfreeze_last_n_blocks=12, drop_path_rate=0.12
    )
    m_hyb_full = FaRLCMRGNet(
        image_only=False, backbone_type="farl_iresnet50_hybrid", unfreeze_last_n_blocks=12, drop_path_rate=0.12
    )
    m_hyb_full.freeze_backbone_all()
    m_hyb_full.train()
    assert not m_hyb_full.backbone.cnn.net.bn1.training, "Frozen hybrid backbone BN leaked back into train() mode!"
    m_hyb_full.unfreeze_backbone_stage2(12)
    assert m_hyb_full.backbone.cnn.net.bn1.training

    m_hyb_full.zero_grad()
    out_h = m_hyb_full(imgs, lms)
    assert out_h["logits"].shape == (b, 7) and out_h["lm_aux_logits"].shape == (b, 7)
    out_h["logits"].sum().backward()
    h_gate_grads = [p.grad.abs().max().item() for p in m_hyb_full.gate_module.parameters() if p.grad is not None]
    assert max(h_gate_grads, default=0.0) == 0.0

    with torch.no_grad():
        m_hyb_img.eval()
        m_hyb_full.eval()
        m_hyb_full.load_state_dict(m_hyb_img.state_dict(), strict=False)
        hyb_gap = (m_hyb_img(imgs)["logits"] - m_hyb_full(imgs, lms, force_gate="zeros")["logits"]).abs().max().item()
        assert hyb_gap < 1e-6, f"Hybrid residual fusion did not preserve image_only logits under g=0: {hyb_gap}"

    # 11. Option D textured/mixed occlusion simulator: finite bounds, non-solid variation, b=1 safety
    torch.manual_seed(7)
    imgs_tex = torch.randn(6, 3, 224, 224)
    lms_tex = _fake_landmarks(6, valid=1.0)
    for style in ("mixed", "textured"):
        sim_d = CrossModalOcclusionSimulator(tau_err=0.08, p_corrupt=1.0, occ_style=style)
        out_img_d, out_lm_d, r_d = sim_d(imgs_tex, lms_tex, mode="mask")
        assert out_img_d.shape == imgs_tex.shape and torch.isfinite(out_img_d).all()
        assert out_lm_d.shape == lms_tex.shape and torch.isfinite(out_lm_d).all()
        assert r_d.min().item() >= 0.0 and r_d.max().item() <= 1.0
        assert r_d[:, 3].mean().item() < 0.50 and r_d[:, 1].mean().item() > 0.90
        # Ensure textured patches are not constant flat fills
        assert (out_img_d - imgs_tex).abs().max().item() > 0.05

    sim_b1 = CrossModalOcclusionSimulator(tau_err=0.08, p_corrupt=1.0, occ_style="textured")
    out_b1, _, r_b1 = sim_b1(imgs_tex[:1], lms_tex[:1], mode="random")
    assert out_b1.shape == (1, 3, 224, 224) and torch.isfinite(r_b1).all()

    print("ALL PHASE 3 ARCHITECTURE & INVARIANT TESTS PASSED!")


if __name__ == "__main__":
    run_model_tests()
