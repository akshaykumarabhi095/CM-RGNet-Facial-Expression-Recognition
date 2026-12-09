# Kaggle GPU Execution Runbook (`@NEW` / FaRL-CMRGNet)

## 1. Before Uploading (Run Locally Once)
Inside `d:\MP_NEW\@NEW`:
```powershell
# 1. Verify data + unit tests + 1-batch dry run pass locally:
..\.venv\Scripts\python.exe tests\test_phase2_data.py
..\.venv\Scripts\python.exe tests\test_phase3_model.py
..\.venv\Scripts\python.exe training\train.py --stage stage1_gate --epochs 1 --batch-size 4 --max-batches 2

# 2. Package dataset + code zips (saved in @NEW/kaggle_upload/):
..\.venv\Scripts\python.exe scripts\package_for_kaggle.py
```
Upload `kaggle_upload/rafdb_v2_dataset.zip` as a private Kaggle Dataset (e.g. `rafdb-v2-aligned`) and `cm_rgnet_code.zip` (e.g. `cm-rgnet-code`), then import [kaggle_pipeline.ipynb](file:///d:/MP_NEW/@NEW/notebooks/kaggle_pipeline.ipynb) into Kaggle (or copy the cells below). Enable **GPU T4 x2** or **P100** + **Internet ON** (to download `FaRL-Base-Patch16-LAIONFace20M-ep64.pth`).

---

## 2. Kaggle Notebook Cells (Copy-Paste in Order)

### Cell 1 — Setup Workspace & Download Official `FaRL` Weights
```python
!cp -r /kaggle/input/cm-rgnet-code/* /kaggle/working/
%cd /kaggle/working

# Download official FacePerceiver FaRL ViT-B/16 checkpoint (~578 MB)
!wget -q --show-progress https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep64.pth -O /kaggle/working/FaRL-Base-Patch16-LAIONFace20M-ep64.pth
!ls -lh /kaggle/working/FaRL-Base-Patch16-LAIONFace20M-ep64.pth
```

### Cell 2 — Run Baseline B1: Image-Only `FaRL` (~45–60 min on T4)
```python
!python training/train.py \
  --stage image_only --variant image_only \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --weights /kaggle/working/FaRL-Base-Patch16-LAIONFace20M-ep64.pth \
  --seed 42 --output-dir /kaggle/working/outputs/A1_image_only_s42
```

### Cell 3 — Stage 1: Frozen-Backbone Gate Pre-Calibration (~20–30 min on T4)
```python
!python training/train.py \
  --stage stage1_gate --variant full \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/A1_image_only_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/stage1_gate_s42
```
*Gate Isolation Check:* Verify in Stage 1 logs that `mask_r_mouth` drops below `0.25` while `mask_r_brows` stays `> 0.75`, and `sunglasses_r_eyes` drops below `0.25`.

### Cell 4 — Stage 2: Joint End-to-End Fine-Tuning (~60–90 min on T4)
```python
!python training/train.py \
  --stage stage2_joint --variant full \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/A1_image_only_s42/best_model.pth \
  --gate-ckpt /kaggle/working/outputs/stage1_gate_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/A5_full_s42
```

### Cell 5 — Required Scientific Ablations (Fair Shared-Init Multi-Seed Protocol)
```python
# A2: No Gate (Forced g=1 everywhere, initialized from identical A1 backbone)
!python training/train.py --stage stage2_joint --variant forced_ones \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/A1_image_only_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/A2_forced_ones_s42

# A3: Coordinate-Only Gate (no grid_sample visual check, fair Stage1 + Stage2)
!python training/train.py --stage stage1_gate --variant geom_only_gate \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/A1_image_only_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/stage1_geom_s42
!python training/train.py --stage stage2_joint --variant geom_only_gate \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/stage1_geom_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/A3_geom_only_s42

# A4: Coupled Gate (no g.detach(), fair Stage1 + Stage2)
!python training/train.py --stage stage1_gate --variant coupled_gate \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/A1_image_only_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/stage1_coupled_s42
!python training/train.py --stage stage2_joint --variant coupled_gate \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db \
  --init-ckpt /kaggle/working/outputs/stage1_coupled_s42/best_model.pth \
  --seed 42 --output-dir /kaggle/working/outputs/A4_coupled_s42
```
*(Repeat `A1`, `A2`, `A5` for `--seed 123` and `--seed 456` for mean ± std reporting.)*

### Cell 6 — Single Final Blind Evaluation on Official Test (`3,068` images, Single-View + Flip TTA)
```python
!python evaluation/evaluator.py \
  --checkpoint /kaggle/working/outputs/A1_image_only_s42/best_model.pth --image-only \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db --split test \
  --save-dir /kaggle/working/outputs/final_test_eval_A1_s42
!python evaluation/evaluator.py \
  --checkpoint /kaggle/working/outputs/A1_image_only_s42/best_model.pth --image-only --tta \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db --split test \
  --save-dir /kaggle/working/outputs/final_test_eval_A1_s42_tta
!python evaluation/evaluator.py \
  --checkpoint /kaggle/working/outputs/A5_full_s42/best_model.pth \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db --split test \
  --save-dir /kaggle/working/outputs/final_test_eval_A5_s42
!python evaluation/evaluator.py \
  --checkpoint /kaggle/working/outputs/A5_full_s42/best_model.pth --tta \
  --data-root /kaggle/input/rafdb-v2-aligned/raf_db --split test \
  --save-dir /kaggle/working/outputs/final_test_eval_A5_s42_tta
```
Download `/kaggle/working/outputs/` locally into `d:\MP_NEW\@NEW\outputs\`.

---

## 3. Option C — Hybrid `FaRL ViT-B/16` + `Glint360K IResNet-50` FPN (`28×28`)
Use [kaggle_option_c.ipynb](file:///d:/MP_NEW/@NEW/notebooks/kaggle_option_c.ipynb) and `--config configs/option_c_hybrid.yaml` (keeps Option B in `configs/base_config.yaml` untouched).
Download both `FaRL-Base-Patch16-LAIONFace20M-ep64.pth` and `glint360k_r50.pth` (`https://huggingface.co/datasets/yueyang2000/msr_export_weights/resolve/main/glint360k_r50.pth`), then run `optC_A1_s42 -> optC_stage1_s42 -> optC_A5_s42 -> evaluator.py (--tta)`. Optionally pass `--train-all` after hyperparameter lock to train across all `12,271` official RAF-DB training images.

---

## 4. FED-RO Real-World Occlusion Evaluation (`400` in-the-wild images)
Run offline alignment (`RetinaFace` with bicubic fallback) + MediaPipe `(68, 6)` landmark extraction locally inside `d:\MP_NEW\@NEW`, then evaluate all Option B / Option C checkpoints cleanly with counterfactual gates (`learned`, `forced_ones`, `forced_zeros`):
```powershell
# 1. Prepare downloaded FED-RO folder -> @NEW/fedro/
..\.venv\Scripts\python.exe scripts\prepare_fedro.py `
  --raw-root "D:\path\to\FED-RO" `
  --out-root fedro `
  --mode auto

# 2. Evaluate all downloaded checkpoints with 2-view TTA (auto-detects Option B & Option C)
..\.venv\Scripts\python.exe evaluation\eval_fedro.py `
  --fedro-root fedro --tta `
  --save-dir results\fedro_eval `
  --checkpoints `
    optB_A1=results\results_option_b\A1_image_only_s42\best_model.pth `
    optB_A5=results\results_option_b\A5_full_s42\best_model.pth `
    optC_A1=results\results_option_c\outputs\optC_A1_s42\best_model.pth `
    optC_A5=results\results_option_c\outputs\optC_A5_s42\best_model.pth
```
*(If FED-RO is already pre-cropped identically to RAF-DB aligned faces, also compare `--mode resize`; if labels use numeric folders `1..7` or `0..6`, pass `--label-scheme rafdb_1based`, `rafdb_0based`, or `fer2013_0based`.)*

---

## 5. Option D — Textured Cross-Image Gate Calibration (`configs/option_d_textured.yaml`)
Upgrades Option C with `occ_style: "mixed"` (in-batch CutPaste textures, curved masks, elliptical lenses, diagonal hand strips, blur smudges), `stage2_p_corrupt: 0.35`, and `logit_adj_tau: 0.25`.
Upload the rebuilt `kaggle_upload/cm_rgnet_code.zip`, then run [kaggle_option_d.ipynb](file:///d:/MP_NEW/@NEW/notebooks/kaggle_option_d.ipynb) on Kaggle (`optD_A1_s42 -> optD_stage1_s42 -> optD_A5_s42 -> evaluator.py`).
Once finished, download `outputs_optD_metrics.zip` + `optD_A5_s42/best_clean_model.pth` locally and evaluate real-world generalization via:
```powershell
..\.venv\Scripts\python.exe evaluation\eval_fedro.py `
  --fedro-root fedro --tta --save-dir results\fedro_eval_optD `
  --checkpoints optD_A5_clean=outputs\optD_A5_s42\best_clean_model.pth optD_A5_best=outputs\optD_A5_s42\best_model.pth
```


