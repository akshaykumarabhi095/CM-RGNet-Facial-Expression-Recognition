"""Prepare FED-RO real-world occluded facial expression images & (68, 6) landmarks.

Offline preprocessing script (requires OpenCV and MediaPipe; optional InsightFace for
RetinaFace similarity alignment). Outputs:
  <out_root>/aligned/<class>/<stem>.jpg
  <out_root>/landmarks/<class>/<stem>.npy
  <out_root>/fedro_manifest.json
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import RAFDB_CLASS_NAMES
from data.landmark_extractor import DualCoordLandmarkExtractor
from evaluation.eval_fedro import IMAGE_EXTS, resolve_fedro_label


def _init_retinaface(det_size: int = 320, det_thresh: float = 0.35):
    try:
        from insightface.app import FaceAnalysis
        from insightface.utils.face_align import norm_crop
    except Exception as exc:
        print(f"[RetinaFace] InsightFace unavailable ({exc}); falling back to bicubic resize.")
        return None, None

    app = FaceAnalysis(
        name="buffalo_sc",
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection"],
    )
    app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=(det_size, det_size))
    return app, norm_crop


def _find_class_root(raw_root: Path, scheme: str) -> Optional[Path]:
    """Locate the directory whose direct subdirectories match emotion labels (up to depth 2)."""
    queue = [raw_root]
    for _ in range(3):
        next_queue: List[Path] = []
        for cand in queue:
            subdirs = [p for p in cand.iterdir() if p.is_dir()]
            matched = 0
            for d in subdirs:
                try:
                    resolve_fedro_label(d.name, scheme=scheme)
                    matched += 1
                except ValueError:
                    continue
            if matched >= 2:
                return cand
            next_queue.extend(subdirs)
        queue = next_queue
        if not queue:
            break
    return None


def _collect_from_folders(raw_root: Path, scheme: str) -> List[Tuple[Path, int]]:
    class_root = _find_class_root(raw_root, scheme=scheme)
    if class_root is None:
        raise FileNotFoundError(
            f"Could not find emotion class subfolders under {raw_root}. "
            "Pass --label-file if using flat image layout or check --label-scheme."
        )
    records: List[Tuple[Path, int]] = []
    for cls_dir in sorted(p for p in class_root.iterdir() if p.is_dir()):
        try:
            label = resolve_fedro_label(cls_dir.name, scheme=scheme)
        except ValueError:
            continue
        for img_path in sorted(cls_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                records.append((img_path, label))
    return records


def _collect_from_label_file(raw_root: Path, label_file: Path, scheme: str) -> List[Tuple[Path, int]]:
    records: List[Tuple[Path, int]] = []
    with open(label_file, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    for row_idx, line in enumerate(lines):
        if "," in line:
            parts = next(csv.reader([line]))
        else:
            parts = line.split()
        if len(parts) < 2:
            continue
        if row_idx == 0 and parts[0].lower() in {"image", "filename", "file", "path"}:
            continue

        rel_str, lbl_tok = parts[0].strip(), parts[1].strip()
        label = resolve_fedro_label(lbl_tok, scheme=scheme)
        cand = raw_root / rel_str
        if not cand.exists():
            matches = list(raw_root.rglob(Path(rel_str).name))
            if not matches:
                raise FileNotFoundError(f"Listed FED-RO image not found: {rel_str} under {raw_root}")
            cand = matches[0]
        records.append((cand, label))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Align FED-RO images and extract (68, 6) landmarks")
    parser.add_argument("--raw-root", type=str, required=True, help="Path to downloaded FED-RO folder")
    parser.add_argument("--out-root", type=str, default=str(Path(__file__).resolve().parent.parent / "fedro"))
    parser.add_argument("--label-file", type=str, default=None, help="Optional CSV/TXT 'path label' mapping")
    parser.add_argument(
        "--label-scheme",
        type=str,
        default="auto",
        choices=["auto", "rafdb_1based", "rafdb_0based", "fer2013_0based"],
    )
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "retinaface", "resize"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--det-size", type=int, default=320)
    parser.add_argument("--det-thresh", type=float, default=0.35)
    parser.add_argument("--min-confidence", type=float, default=0.30)
    parser.add_argument(
        "--mean-landmarks",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "raf_db" / "landmarks" / "mean_landmarks.npy"),
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"FED-RO raw root does not exist: {raw_root}")

    if args.label_file:
        records = _collect_from_label_file(raw_root, Path(args.label_file), args.label_scheme)
    else:
        records = _collect_from_folders(raw_root, args.label_scheme)
    if not records:
        raise RuntimeError(f"Found 0 images in FED-RO source: {raw_root}")

    face_app, norm_crop_fn = (None, None)
    if args.mode in ("auto", "retinaface"):
        face_app, norm_crop_fn = _init_retinaface(det_size=args.det_size, det_thresh=args.det_thresh)
        if args.mode == "retinaface" and face_app is None:
            raise RuntimeError("--mode retinaface requested but insightface failed to initialize.")

    mean_lm_path = args.mean_landmarks if (args.mean_landmarks and Path(args.mean_landmarks).exists()) else None
    extractor = DualCoordLandmarkExtractor(
        min_detection_confidence=args.min_confidence,
        pad_rescue_px=48,
        mean_landmarks_path=mean_lm_path,
    )

    align_stats = Counter()
    lm_stats = Counter()
    class_stats = Counter()
    manifest_samples: List[Dict] = []

    try:
        for idx, (src_path, label) in enumerate(tqdm(records, desc="Preparing FED-RO", unit="img")):
            img_bgr = cv2.imread(str(src_path))
            if img_bgr is None:
                raise RuntimeError(f"cv2.imread failed for {src_path}")
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            align_status = "resize"
            aligned_rgb = None
            if face_app is not None and norm_crop_fn is not None:
                faces = face_app.get(img_bgr)
                if faces:
                    best = max(faces, key=lambda f: float(f.det_score))
                    aligned_rgb = norm_crop_fn(rgb, landmark=best.kps, image_size=args.img_size)
                    align_status = "retinaface"
                else:
                    align_status = "resize_fallback"
            if aligned_rgb is None:
                aligned_rgb = cv2.resize(rgb, (args.img_size, args.img_size), interpolation=cv2.INTER_CUBIC)

            lms, lm_status = extractor.extract(aligned_rgb)
            cls_name = RAFDB_CLASS_NAMES[label]
            rel_stem = f"{cls_name.lower()}/{idx:04d}_{src_path.stem}"
            img_rel = Path("aligned") / f"{rel_stem}.jpg"
            lm_rel = Path("landmarks") / f"{rel_stem}.npy"

            img_dst = out_root / img_rel
            lm_dst = out_root / lm_rel
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            lm_dst.parent.mkdir(parents=True, exist_ok=True)

            aligned_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_dst), aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            np.save(str(lm_dst), lms.astype(np.float32))

            align_stats[align_status] += 1
            lm_stats[lm_status] += 1
            class_stats[cls_name] += 1
            manifest_samples.append({
                "image": img_rel.as_posix(),
                "landmark": lm_rel.as_posix(),
                "label": int(label),
                "class_name": cls_name,
                "align_status": align_status,
                "landmark_status": lm_status,
                "source": str(src_path),
            })
    finally:
        extractor.close()

    manifest = {
        "dataset": "FED-RO",
        "num_samples": len(manifest_samples),
        "image_size": args.img_size,
        "class_names": RAFDB_CLASS_NAMES,
        "class_counts": dict(class_stats),
        "alignment_stats": dict(align_stats),
        "landmark_stats": dict(lm_stats),
        "samples": manifest_samples,
    }
    manifest_path = out_root / "fedro_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Prepared {len(manifest_samples)} FED-RO samples -> {out_root}\n"
        f"  Classes   : {dict(class_stats)}\n"
        f"  Alignment : {dict(align_stats)}\n"
        f"  Landmarks : {dict(lm_stats)}\n"
        f"  Manifest  : {manifest_path}"
    )


if __name__ == "__main__":
    main()
