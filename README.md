# CM-RGNet (FaRL-CMRGNet): Cross-Modal Region-Gated Facial Expression Network

A dual-stream, occlusion-robust **Facial Expression Recognition (FER)** framework combining semantic face-text Vision Transformer features (**FaRL ViT-B/16**), high-resolution convolutional identity features (**Glint360K IResNet-50 FPN**), and an anchor-augmented **Edge-Enhanced Graph Attention Network (GAT)** over 68 facial landmarks with a **4-region cross-modal reliability gate**.

Includes end-to-end training & counterfactual ablation pipelines (**RAF-DB** + **FED-RO**), zero-heavy-dependency Kaggle/Colab evaluation scripts, and a real-time **FastAPI** web demo supporting multi-face upload, Grad-CAM attention maps, MediaPipe FaceMesh overlays, live webcam detection, and video annotation.

---

## 1. Why CM-RGNet? (The Core Idea in Simple Words)

Standard landmark-guided FER models fail when part of a face is blocked (masks, sunglasses, hands, scarves, hair): landmark detectors like MediaPipe often **hallucinate smooth coordinates** over the occlusion, feeding false facial geometry into the emotion classifier.

**CM-RGNet fixes this in four simple steps:**
1. **Extract dual visual features:** `FaRL ViT-B/16` (`14×14` semantic face features) + `Glint360K IResNet-50 FPN` (`28×28` sharp local features) are fused into a **`28×28×256`** spatial feature grid (`784` tokens).
2. **Build a geometric facial graph:** 68 MediaPipe landmarks (in both full-image and tight-face coordinates) are connected across **`254` contour chains, lip/eye rings, and cross-region anchor edges**, then encoded by a 2-layer **Edge-Enhanced GAT**.
3. **Verify each region visually (`grid_sample` Gate):** Visual features are sampled directly at each landmark's pixel position and compared against the landmark graph embeddings across **4 disjoint facial regions** (`jaw`, `brows`, `eyes_nose`, `mouth`). A **detached reliability gate** predicts `r_hat ∈ [0, 1]^4` (`g = r_hat^2`), keeping classification loss gradients from collapsing the occlusion detector (`detach_gate=True`).
4. **Fuse safely with residual fallback:** Gated region tokens attend to the 784 visual patch tokens via cross-attention and fuse residually into a normalized **Cosine Classifier** (`f_fused = f_img + res_scale * delta_lm`). If a face is completely unrecoverable (`g = 0`), the model smoothly degrades to its clean image-only stream (`< 1e-6` logit gap).

---

## 2. Key Engineering Variants

| Option | Config | Backbone | Training Occlusion Style | Purpose |
|---|---|---|---|---|
| **Option B** | [configs/base_config.yaml](configs/base_config.yaml) | `FaRL ViT-B/16` (`14×14`) | Solid boxes + geom drift | Pure ViT baseline with Stage-1 decoupled gating |
| **Option C** | [configs/option_c_hybrid.yaml](configs/option_c_hybrid.yaml) | `FaRL ViT-B/16` + `IResNet-50 FPN` (`28×28`) | Solid boxes + geom drift | **Best cross-dataset FED-RO generalization (`71.75%`)** |
| **Option D** | [configs/option_d_textured.yaml](configs/option_d_textured.yaml) | `FaRL ViT-B/16` + `IResNet-50 FPN` (`28×28`) | **Mixed** (in-batch CutPaste textures, ellipses, diagonal hands, blur, solid) + `logit_adj_tau=0.25` | **Higher clean RAF-DB (`90.97%`) & textured-sunglasses gating** |

---

## 3. Verified Results (2-View Flip TTA, `seed=42`)

### A. Official RAF-DB Test Set (`3,068` images) & Zero-Shot Real-World FED-RO (`400` occluded images)

| Model / Variant | RAF-DB Clean Acc | RAF-DB Clean Macro-F1 | FED-RO Acc (`Learned`) | FED-RO Macro-F1 (`Learned`) | FED-RO `g=0` (No Landmarks) |
|---|---:|---:|---:|---:|---:|
| `optB_A1` (`FaRL` image-only) | `90.35%` | `84.63%` | `70.00%` | `68.13%` | — |
| `optB_A5` (`Option B` full) | `89.93%` | `83.56%` | `69.25%` | `67.28%` | `69.00% / 67.06%` |
| `optC_A1` (`Hybrid` image-only) | `90.45%` | `84.70%` | `70.00%` | `67.90%` | — |
| **`optC_A5_clean` (`Option C` Ep 12)** | `90.87%` | **`85.41%`** | **`71.75%`** | **`69.83%`** | `70.75% / 68.87%` |
| `optC_A5_best` (`Option C` Ep 31) | `90.68%` | `84.84%` | `69.75%` | `67.36%` | `69.50% / 67.04%` |
| `optC_A5_trainall` (`12,271` train imgs) | **`91.33%`** | **`85.58%`** | `69.50%` | `66.61%` | `69.25% / 66.66%` |
| **`optD_A5_best` (`Option D` Ep 35)** | **`90.97%`** | `85.17%` | `71.00%` | `69.04%` | `69.75% / 67.40%` |

### B. Counterfactual & Ablation Findings (Recorded JSON Logs in `results/`)
- **Hybrid + GAT helps real occlusions:** On FED-RO, `optC_A5_clean` (`71.75%`) gains **`+1.75%` Acc / `+1.93%` Macro-F1** over the hybrid image-only baseline (`70.00% / 67.90%`) and drops by `-1.00%` when turning landmarks off (`g=0: 70.75%`). Similarly, `optD_A5_best` (`71.00%`) beats its own `g=0` ablation (`69.75%`) by **`+1.25%` Acc / `+1.64%` F1**.
- **Stage-1 decoupled gate calibration prevents collapse (`optC_A2` vs `optC_A5`):** Without Stage-1 calibration (`optC_A2` forced `g=1`, `91.49%` clean RAF-DB), predicted reliability collapsed to `r_hat ≈ 0.43–0.46` (`ECE = 0.5534`) and FED-RO dropped to `69.25%` (`learned`).
- **Textured occlusions improve mixed-occlusion gating (`Option D`):** Under mixed textured RAF-DB test occlusions (`eval_optD_A5_clean_mixed_tta`), `Learned` outperformed `Forced g=1` and `Forced g=0` on both masks (`76.87%` vs `76.67% / 75.81%`) and sunglasses (`78.39%` vs `77.33% / 77.93%`).
- **Honest limitation:** On real-world FED-RO images (`389/400` MediaPipe-detected, `2.7%` fallback), `r_hat` stays high (`~0.985–0.999`), so `Learned` matches `Forced g=1` on top-1 accuracy (`71.75% == 71.75%` on Option C, `71.00% == 71.00%` on Option D). The FED-RO gain comes from the **hybrid visual + GAT cross-attention representation** rather than selective gate suppression of unseen real objects.

---

## 4. Repository Structure

```text
├── configs/
│   ├── base_config.yaml          # Option B (FaRL ViT-B/16)
│   ├── option_c_hybrid.yaml      # Option C (FaRL + Glint360K IResNet-50 FPN)
│   └── option_d_textured.yaml    # Option D (Textured CutPaste + logit_adj_tau=0.25)
├── data/
│   ├── corruption.py             # Paired RGB (solid/textured/mixed) & landmark occlusion simulator
│   ├── dataset.py                # Dual-coord RAF-DB v2 loader (train, val, train_all, test)
│   ├── graph_builder.py          # 68-node, 254-edge anatomical & anchor topology
│   ├── landmark_extractor.py     # MediaPipe FaceMesh + pad rescue + mean fallback (offline prep)
│   ├── landmark_mapping.py       # 68-point dlib-to-MediaPipe mapping, 4 regions & L/R flip permutation
│   └── transforms.py             # Synchronized geometric & photometric augmentations
├── models/
│   ├── farl_backbone.py          # Pure-PyTorch CLIP ViT-B/16 compatible with FaRL checkpoints
│   ├── iresnet_fpn.py            # Pure-PyTorch InsightFace IResNet-50 + 28x28 FPN head
│   ├── hybrid_backbone.py        # Spatial & global fusion of FaRL + IResNet-50 FPN
│   ├── anchor_gat.py             # 2-layer EdgeEnhancedGATConv
│   ├── cross_modal_gate.py       # grid_sample visual-landmark reliability gate (4 disjoint regions)
│   └── cm_rgnet.py               # Full FaRL-CMRGNet with residual cosine cross-attention
├── losses/losses.py              # LogitAdjustedCrossEntropy, RegionReliabilityLoss, SupConLoss
├── training/train.py             # Stage-1 gate calibration & Stage-2 joint training + ModelEMA
├── evaluation/
│   ├── evaluator.py              # RAF-DB test counterfactual evaluator (Learned, g=1, g=0, ECE, TTA)
│   └── eval_fedro.py             # Pure-runtime FED-RO multi-checkpoint evaluator
├── scripts/
│   ├── create_split.py           # Deterministic 80/20 train/val split manifest generator
│   ├── prepare_dataset.py        # Offline RAF-DB alignment & landmark cache extraction
│   ├── prepare_fedro.py          # Offline FED-RO RetinaFace/resize alignment & landmark extraction
│   └── package_for_kaggle.py     # Builds clean runtime cm_rgnet_code.zip (AST-pure, no cv2/PyG)
├── demo/
│   ├── app.py                    # FastAPI server (/predict, /predict-multi, /predict-video, /api/model)
│   ├── inference.py              # Multi-face RetinaFace/Haar alignment, FaceMesh & spatial Grad-CAM
│   └── static/                   # Sidebar web UI (image upload, live webcam, video upload, theme toggle)
├── notebooks/                    # Kaggle & Colab execution notebooks (Option B, C, D)
├── results/                      # Saved benchmark metrics JSONs & epoch histories
└── tests/                        # Data integrity, model invariants, FED-RO & demo API smoke tests
```

---

## 5. Installation & Setup

### Step 1 — Create Environment & Install Dependencies
```bash
git clone https://github.com/akshaykumarabhi095/CM-RGNet-Facial-Expression-Recognition.git
cd CM-RGNet-Facial-Expression-Recognition

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch for your CUDA version first (https://pytorch.org/get-started/locally/), then:
pip install -r requirements.txt
```

### Step 2 — Download Pretrained Weights (For Training From Scratch)
- **FaRL ViT-B/16** (~578 MB): [FaRL-Base-Patch16-LAIONFace20M-ep64.pth](https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep64.pth)
- **Glint360K IResNet-50** (~166 MB): [glint360k_r50.pth](https://huggingface.co/datasets/yueyang2000/msr_export_weights/resolve/main/glint360k_r50.pth)

*(Weights are only required when training Stage 0/1 from scratch; evaluation and the web demo load everything directly from your trained checkpoint `.pth`.)*

---

## 6. How to Run

### A. Verify Installation & Architecture Tests
```bash
python tests/test_phase3_model.py
python tests/test_fedro_eval.py
```
*(If RAF-DB images and trained checkpoints are present locally under `raf_db/` and `results/`, also run `python tests/test_phase2_data.py` and `python tests/test_demo.py`.)*

### B. Launch the Live Webcam, Image & Video Web Demo
Place your trained checkpoint (e.g., `optC_A5_s42/best_clean_model.pth`) under `results/` (or pass `CHECKPOINT_PATH=/path/to/best_clean_model.pth`):
```bash
python -m demo.app
```
Then open **http://127.0.0.1:8000** in your browser:
- **Home (Image Analysis):** Upload any single/multi-face photo to inspect **Original**, **478-point FaceMesh Landmarks**, **Spatial Grad-CAM Attention Map**, **7-Emotion Probabilities**, **4-Region Gate Reliability (`r_hat`)**, and download a composite PNG summary.
- **Live Camera:** Click **Start Camera** -> **Capture** (full analysis) or **Live Mode** (continuous bounding-box & emotion overlay).
- **Video Upload:** Upload an `.mp4` clip to generate an annotated video, emotion distribution summary, and frame-by-frame CSV export.
- **Checkpoint Switcher:** Switch live between Option B, Option C, and Option D models right from the sidebar dropdown.

### C. Prepare Datasets (Local Once)
```bash
# 1. RAF-DB (place official RAF-DB aligned folders under raf_db/train and raf_db/test)
python scripts/create_split.py --data-root raf_db --seed 42 --val-ratio 0.20
python scripts/prepare_dataset.py --data-root raf_db --mode resize_aligned --img-size 224

# 2. FED-RO (for real-world occluded evaluation)
# Use --mode resize if using pre-cropped FED-RO_crop (256x256), or --mode auto for raw unaligned images
python scripts/prepare_fedro.py --raw-root path/to/FED-RO_crop --out-root fedro --mode resize
```

### D. Train Option C or Option D (Colab / Kaggle / Local GPU)
```bash
# 1. Image-only hybrid baseline (A1)
python training/train.py --config configs/option_c_hybrid.yaml --stage image_only --variant image_only \
  --data-root raf_db --weights FaRL-Base-Patch16-LAIONFace20M-ep64.pth --cnn-weights glint360k_r50.pth \
  --seed 42 --output-dir outputs/optC_A1_s42

# 2. Stage 1: Frozen-backbone reliability gate pre-calibration (use option_d_textured.yaml for mixed textured occlusions)
python training/train.py --config configs/option_d_textured.yaml --stage stage1_gate --variant full \
  --data-root raf_db --init-ckpt outputs/optC_A1_s42/best_model.pth \
  --seed 42 --output-dir outputs/optD_stage1_s42

# 3. Stage 2: Joint end-to-end fine-tuning
python training/train.py --config configs/option_d_textured.yaml --stage stage2_joint --variant full \
  --data-root raf_db --init-ckpt outputs/optC_A1_s42/best_model.pth \
  --gate-ckpt outputs/optD_stage1_s42/best_model.pth \
  --seed 42 --output-dir outputs/optD_A5_s42
```
*(See [KAGGLE_RUNBOOK.md](KAGGLE_RUNBOOK.md) and `notebooks/` for full Kaggle/Colab notebooks and `A2–A4` ablation commands. Package clean code for cloud runs with `python scripts/package_for_kaggle.py --code-only`.)*

### E. Evaluate on RAF-DB Test & FED-RO
```bash
# Official RAF-DB test counterfactual evaluation (2-view flip TTA)
python evaluation/evaluator.py --checkpoint outputs/optD_A5_s42/best_model.pth \
  --tta --occ-style solid --data-root raf_db --split test --save-dir outputs/eval_optD_tta

# Real-world FED-RO multi-checkpoint evaluation
python evaluation/eval_fedro.py --fedro-root fedro --tta --save-dir results/fedro_eval \
  --checkpoints optC_A5_clean=results/results_option_c/outputs/optC_A5_s42/best_clean_model.pth
```

---

## 7. Notes & Limitations
- **Runtime Purity:** All runtime modules (`models/`, `losses/`, `training/`, `evaluation/`) require **only pure PyTorch + standard scientific Python** (`torch`, `torchvision`, `numpy`, `Pillow`, `PyYAML`, `scikit-learn`) with **zero `torch_geometric`, `cv2`, `mediapipe`, or `insightface` dependencies** inside training/evaluation loops.
- **Single-Seed Runs:** All currently logged experiments use `seed=42`; running additional seeds (`123`, `456`) is recommended before reporting variance in publications.
