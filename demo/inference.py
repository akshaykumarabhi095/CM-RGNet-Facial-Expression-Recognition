"""Thread-safe inference engine for FaRL-CMRGNet demo (multi-face, Grad-CAM, FaceMesh, video)."""

import base64
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from data.dataset import RAFDB_CLASS_NAMES
from data.landmark_extractor import DualCoordLandmarkExtractor
from data.landmark_mapping import FLIP_PERMUTATION, REGION_ORDER
from evaluation.evaluator import flip_landmarks_tensor
from models.cm_rgnet import FaRLCMRGNet
from training.train import get_transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CFG_PATH = REPO_ROOT / "configs" / "base_config.yaml"

PREFERRED_CHECKPOINTS: List[Tuple[str, str, str]] = [
    (
        "optC_A5_clean",
        "Option C Full · Best Clean (71.75% FED-RO | 90.87% RAF-DB)",
        "results/results_option_c/outputs/optC_A5_s42/best_clean_model.pth",
    ),
    (
        "optD_A5_best",
        "Option D Textured · Best (90.97% RAF-DB | 71.00% FED-RO)",
        "results/results_option_d/optD_A5_s42/best_model.pth",
    ),
    (
        "optD_A5_clean",
        "Option D Textured · Clean (90.74% RAF-DB | 70.50% FED-RO)",
        "results/results_option_d/optD_A5_s42/best_clean_model.pth",
    ),
    (
        "optC_A5_best",
        "Option C Full · Best Joint (90.68% RAF-DB | 69.75% FED-RO)",
        "results/results_option_c/outputs/optC_A5_s42/best_model.pth",
    ),
    (
        "optC_A5_trainall",
        "Option C Full · TrainAll 12k (91.33% RAF-DB | 69.50% FED-RO)",
        "results/opt_c_results_ablations/outputs/optC_A5_trainall_s42/best_model.pth",
    ),
    (
        "optC_A1",
        "Option C Image-Only Baseline (90.45% RAF-DB | 70.00% FED-RO)",
        "results/results_option_c/outputs/optC_A1_s42/best_model.pth",
    ),
    (
        "optB_A5",
        "Option B ViT-Only Full (89.93% RAF-DB | 69.25% FED-RO)",
        "results/results_option_b/A5_full_s42/best_model.pth",
    ),
    (
        "optB_A1",
        "Option B ViT-Only Baseline (90.35% RAF-DB | 70.00% FED-RO)",
        "results/results_option_b/A1_image_only_s42/best_model.pth",
    ),
]

EMOTION_BGR_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Surprise": (11, 158, 245),
    "Fear": (246, 92, 139),
    "Disgust": (129, 185, 16),
    "Happiness": (36, 191, 251),
    "Sadness": (246, 130, 59),
    "Anger": (68, 68, 239),
    "Neutral": (184, 163, 148),
}


def discover_checkpoints() -> List[Dict[str, str]]:
    """Return ordered metadata dicts for all available checkpoints under @NEW/results."""
    found: List[Dict[str, str]] = []
    seen_paths = set()
    for cid, label, rel in PREFERRED_CHECKPOINTS:
        p = (REPO_ROOT / rel).resolve()
        if p.exists():
            seen_paths.add(p)
            found.append({"id": cid, "label": label, "path": str(p)})

    res_dir = REPO_ROOT / "results"
    if res_dir.exists():
        for p in sorted(res_dir.rglob("best*.pth")):
            rp = p.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            rel_label = str(p.relative_to(res_dir)).replace("\\", "/")
            found.append({"id": rel_label, "label": rel_label, "path": str(rp)})
    return found


def _encode_bgr_b64_raw(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class CMRGNetDemoEngine:
    """Thread-safe inference wrapper supporting Option B/C/D checkpoints, Grad-CAM, and video."""

    def __init__(self, checkpoint_path: Optional[str] = None, fallback_cfg_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.flip_perm = torch.as_tensor(FLIP_PERMUTATION, device=self.device, dtype=torch.long)

        cfg_p = fallback_cfg_path or DEFAULT_CFG_PATH
        with open(cfg_p, "r", encoding="utf-8") as f:
            self.fallback_cfg = yaml.safe_load(f)

        mean_lm_p = REPO_ROOT / "raf_db" / "landmarks" / "mean_landmarks.npy"
        self.extractor = DualCoordLandmarkExtractor(
            min_detection_confidence=0.30,
            pad_rescue_px=48,
            mean_landmarks_path=str(mean_lm_p) if mean_lm_p.exists() else None,
        )
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles
        self._mp_face_mesh = mp.solutions.face_mesh

        self._face_app, self._norm_crop = self._init_face_detector()
        self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        self.model: Optional[FaRLCMRGNet] = None
        self.val_tfm = None
        self.image_size = 224
        self.active_meta: Dict = {}

        available = discover_checkpoints()
        target = checkpoint_path or (available[0]["path"] if available else None)
        if not target:
            raise FileNotFoundError("No checkpoints found under @NEW/results/.")
        self.load_checkpoint(target)

    @staticmethod
    def _init_face_detector():
        try:
            from insightface.app import FaceAnalysis
            from insightface.utils.face_align import norm_crop

            app = FaceAnalysis(
                name="buffalo_sc",
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection"],
            )
            app.prepare(ctx_id=-1, det_thresh=0.35, det_size=(320, 320))
            return app, norm_crop
        except Exception as exc:
            print(f"[Demo] RetinaFace unavailable ({exc}); using OpenCV Haar cascade.")
            return None, None

    def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """Load or hot-swap a saved Option B/C/D checkpoint cleanly."""
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            ckpt = torch.load(p, map_location=self.device, weights_only=False)
            ckpt_args = ckpt.get("args", {})
            eval_cfg = ckpt.get("config", self.fallback_cfg)
            variant = ckpt_args.get("variant", "full")
            image_only = (ckpt_args.get("stage") == "image_only") or (variant == "image_only")

            model = FaRLCMRGNet(
                num_classes=eval_cfg["dataset"]["num_classes"],
                proj_dim=eval_cfg["model"]["proj_dim"],
                gat_hidden_dim=eval_cfg["model"]["gat_hidden_dim"],
                gat_heads=eval_cfg["model"]["gat_num_heads"],
                gat_dropout=eval_cfg["model"]["gat_dropout"],
                unfreeze_last_n_blocks=0,
                drop_path_rate=float(eval_cfg["model"].get("drop_path_rate", 0.12)),
                backbone_type=eval_cfg["model"].get("backbone_type", "farl_vit_b16"),
                freeze_cnn_stem=bool(eval_cfg["model"].get("freeze_cnn_stem", False)),
                detach_gate=(variant != "coupled_gate"),
                use_visual_gate=(variant != "geom_only_gate"),
                image_only=image_only,
            ).to(self.device)
            model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
            model.eval()

            img_size = int(eval_cfg["dataset"]["image_size"])
            _, val_tfm = get_transforms(img_size)
            self.model = model
            self.val_tfm = val_tfm
            self.image_size = img_size

            resolved = p.resolve()
            cid, label = p.name, str(p)
            for item in discover_checkpoints():
                if Path(item["path"]).resolve() == resolved:
                    cid, label = item["id"], item["label"]
                    break

            self.active_meta = {
                "id": cid,
                "label": label,
                "path": str(resolved),
                "backbone_type": eval_cfg["model"].get("backbone_type", "farl_vit_b16"),
                "variant": variant,
                "image_only": image_only,
                "epoch": ckpt.get("epoch"),
                "device": str(self.device),
            }
            return self.active_meta

    def _detect_and_align_faces(
        self, img_bgr: np.ndarray, crop_mode: str = "auto", max_faces: int = 6, allow_center_fallback: bool = True
    ) -> List[Dict]:
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if crop_mode == "prealigned":
            aligned = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_CUBIC)
            return [{"bbox": [0, 0, w, h], "aligned_rgb": aligned, "align_method": "prealigned"}]

        if self._face_app is not None and self._norm_crop is not None:
            faces = self._face_app.get(img_bgr)
            if faces:
                faces = sorted(faces, key=lambda f: float(f.bbox[0]))[:max_faces]
                out = []
                for f in faces:
                    x1, y1, x2, y2 = [int(round(v)) for v in f.bbox[:4]]
                    aligned = self._norm_crop(rgb, landmark=f.kps, image_size=self.image_size)
                    out.append({
                        "bbox": [max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
                        "aligned_rgb": aligned,
                        "align_method": "retinaface",
                    })
                return out

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
        if len(rects) > 0:
            rects = sorted(rects, key=lambda r: int(r[0]))[:max_faces]
            out = []
            for x, y, fw, fh in rects:
                pad_x, pad_y = int(fw * 0.14), int(fh * 0.14)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
                crop = cv2.resize(rgb[y1:y2, x1:x2], (self.image_size, self.image_size), interpolation=cv2.INTER_CUBIC)
                out.append({"bbox": [int(x1), int(y1), int(x2), int(y2)], "aligned_rgb": crop, "align_method": "haar"})
            return out

        if allow_center_fallback:
            side = min(h, w)
            cy, cx = h // 2, w // 2
            y1, x1 = cy - side // 2, cx - side // 2
            crop = cv2.resize(rgb[y1 : y1 + side, x1 : x1 + side], (self.image_size, self.image_size), interpolation=cv2.INTER_CUBIC)
            return [{"bbox": [int(x1), int(y1), int(x1 + side), int(y1 + side)], "aligned_rgb": crop, "align_method": "center_crop"}]
        return []

    def _compute_spatial_gradcam(
        self, img_t: torch.Tensor, lm_t: torch.Tensor, pred_idx: int, force_gate: Optional[str], aligned_rgb: np.ndarray
    ) -> np.ndarray:
        """Compute Gradient-weighted CAM directly on backbone spatial features f_spatial."""
        captured: Dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            f_sp = out[1]
            if f_sp.requires_grad:
                f_sp.retain_grad()
                captured["feat"] = f_sp

        handle = self.model.backbone.register_forward_hook(_hook)
        img_cam = img_t.detach().requires_grad_(True)
        img_only = self.active_meta["image_only"]
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                out = self.model(img_cam, None if img_only else lm_t, force_gate=force_gate)
                score = out["logits"][0, pred_idx]
            score.backward()

            feat = captured.get("feat")
            if feat is None or feat.grad is None:
                return cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)

            weights = feat.grad.float().mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * feat.float()).sum(dim=1)).squeeze(0)
            cam = cam - cam.min()
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            cam_np = cv2.resize(cam.detach().cpu().numpy(), (self.image_size, self.image_size), interpolation=cv2.INTER_CUBIC)
            cam_u8 = np.uint8(np.clip(cam_np * 255.0, 0, 255))
            heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
            aligned_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
            return cv2.addWeighted(aligned_bgr, 0.55, heatmap_bgr, 0.45, 0)
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)

    def _draw_facemesh_bgr(self, aligned_rgb: np.ndarray) -> np.ndarray:
        """Render classic 478-point MediaPipe FaceMesh tessellation and contours on crop."""
        canvas_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
        res = self.extractor._face_mesh.process(aligned_rgb)
        if res.multi_face_landmarks:
            face_lm = res.multi_face_landmarks[0]
            self._mp_drawing.draw_landmarks(
                image=canvas_bgr,
                landmark_list=face_lm,
                connections=self._mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_tesselation_style(),
            )
            self._mp_drawing.draw_landmarks(
                image=canvas_bgr,
                landmark_list=face_lm,
                connections=self._mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_contours_style(),
            )
        return canvas_bgr

    def _infer_crop(
        self,
        aligned_rgb: np.ndarray,
        use_tta: bool,
        force_gate: Optional[str],
        include_visuals: bool,
    ) -> Dict:
        t0 = time.perf_counter()
        lms_np, lm_status = self.extractor.extract(aligned_rgb)
        img_t = self.val_tfm(Image.fromarray(aligned_rgb)).unsqueeze(0).to(self.device)
        lm_t = torch.from_numpy(lms_np).unsqueeze(0).to(self.device)

        fg = "ones" if (self.active_meta["variant"] == "forced_ones" and force_gate is None) else force_gate
        img_only = self.active_meta["image_only"]

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                out = self.model(img_t, None if img_only else lm_t, force_gate=fg)
                probs = F.softmax(out["logits"].float(), dim=-1)
                r_hat = out["r_hat"].float() if not img_only else None
                if use_tta:
                    img_f = torch.flip(img_t, dims=[3])
                    lm_f = None if img_only else flip_landmarks_tensor(lm_t, self.flip_perm)
                    out_f = self.model(img_f, lm_f, force_gate=fg)
                    probs = 0.5 * (probs + F.softmax(out_f["logits"].float(), dim=-1))
                    if not img_only:
                        r_hat = 0.5 * (r_hat + out_f["r_hat"].float())

        probs_np = probs.squeeze(0).cpu().numpy()
        pred_idx = int(probs_np.argmax())
        r_np = None if r_hat is None else r_hat.squeeze(0).cpu().numpy()

        result: Dict = {
            "prediction": RAFDB_CLASS_NAMES[pred_idx],
            "confidence": float(probs_np[pred_idx]),
            "probabilities": {c: float(probs_np[i]) for i, c in enumerate(RAFDB_CLASS_NAMES)},
            "landmark_status": lm_status,
            "reliability": None if r_np is None else {r: float(r_np[i]) for i, r in enumerate(REGION_ORDER)},
        }

        if include_visuals:
            raw_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
            mesh_bgr = self._draw_facemesh_bgr(aligned_rgb)
            cam_bgr = self._compute_spatial_gradcam(img_t, lm_t, pred_idx, fg, aligned_rgb)
            result["raw_face_b64"] = _encode_bgr_b64_raw(raw_bgr)
            result["cropped_face_b64"] = _encode_bgr_b64_raw(mesh_bgr)
            result["gradcam_b64"] = _encode_bgr_b64_raw(cam_bgr)

        result["inference_time_ms"] = int(round((time.perf_counter() - t0) * 1000.0))
        return result

    def predict_multi_face(
        self,
        img_bgr: np.ndarray,
        use_tta: bool = True,
        include_visuals: bool = True,
        allow_center_fallback: bool = True,
    ) -> Dict:
        """Detect all faces and return predictions matching the UI card schema."""
        with self._lock:
            detections = self._detect_and_align_faces(
                img_bgr, crop_mode="auto", allow_center_fallback=allow_center_fallback
            )
            if not detections:
                return {"error": "No faces detected in image.", "faces": []}

            faces_out: List[Dict] = []
            for det in detections:
                pred = self._infer_crop(
                    det["aligned_rgb"], use_tta=use_tta, force_gate=None, include_visuals=include_visuals
                )
                faces_out.append({
                    "bbox": det["bbox"],
                    "align_method": det["align_method"],
                    **pred,
                })
            return {"faces": faces_out, "model": self.active_meta}

    def predict_single(self, img_bgr: np.ndarray, use_tta: bool = True) -> Dict:
        res = self.predict_multi_face(img_bgr, use_tta=use_tta, include_visuals=True, allow_center_fallback=True)
        if "error" in res and not res.get("faces"):
            return {"error": res["error"]}
        return res["faces"][0]

    def predict_video(self, input_path: str, output_path: str, frame_skip: int = 3) -> Dict:
        """Annotate uploaded video frame-by-frame with emotion boxes and return summary stats."""
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return {"error": "Could not open uploaded video file."}

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        processed_count = 0
        last_preds: List[Dict] = []
        frame_stats: List[Dict] = []
        emotion_counts: Dict[str, int] = {c: 0 for c in RAFDB_CLASS_NAMES}

        with self._lock:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_skip == 0:
                    dets = self._detect_and_align_faces(frame, crop_mode="auto", allow_center_fallback=False)
                    last_preds = []
                    for face_id, det in enumerate(dets):
                        pred = self._infer_crop(det["aligned_rgb"], use_tta=False, force_gate=None, include_visuals=False)
                        last_preds.append({
                            "bbox": det["bbox"],
                            "prediction": pred["prediction"],
                            "confidence": pred["confidence"],
                        })
                        frame_stats.append({
                            "frame": frame_idx,
                            "time_sec": round(frame_idx / fps, 3),
                            "face_id": face_id,
                            "prediction": pred["prediction"],
                            "confidence": round(pred["confidence"], 3),
                        })
                        emotion_counts[pred["prediction"]] += 1
                    processed_count += 1

                annotated = frame.copy()
                for p in last_preds:
                    x1, y1, x2, y2 = p["bbox"]
                    color = EMOTION_BGR_COLORS.get(p["prediction"], (255, 255, 255))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"{p['prediction']} {p['confidence']*100:.0f}%"
                    font_scale = max(0.6, min(1.4, width / 900.0))
                    thick = max(2, int(round(font_scale * 2)))
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
                    cv2.rectangle(annotated, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
                    cv2.putText(annotated, label, (x1 + 4, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick)

                out.write(annotated)
                frame_idx += 1

        cap.release()
        out.release()

        total = sum(emotion_counts.values())
        dist = {k: round((v / total) * 100.0, 1) for k, v in emotion_counts.items()} if total > 0 else {}
        return {
            "total_frames": frame_idx,
            "processed_frames": processed_count,
            "fps": fps,
            "output_path": output_path,
            "emotion_distribution": dist,
            "frame_stats": frame_stats,
        }
