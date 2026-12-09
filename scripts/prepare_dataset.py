"""Phase 2 preprocessing: build 224x224 aligned images + dual-coord (68, 6) landmarks.

Runs locally once before zipping @NEW/raf_db for Kaggle GPU training.
Supports pre-aligned RAF-DB (bicubic 224x224 resize) and RetinaFace alignment
for external unaligned benchmarks such as FED-RO.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.landmark_extractor import DualCoordLandmarkExtractor

_WORKER_EXTRACTOR: DualCoordLandmarkExtractor | None = None
_WORKER_IMG_SIZE: int = 224
_WORKER_MODE: str = "resize_aligned"
_WORKER_FACE_APP = None


def _init_worker(min_conf: float, pad_px: int, image_size: int, mode: str) -> None:
    global _WORKER_EXTRACTOR, _WORKER_IMG_SIZE, _WORKER_MODE, _WORKER_FACE_APP
    _WORKER_EXTRACTOR = DualCoordLandmarkExtractor(
        min_detection_confidence=min_conf,
        pad_rescue_px=pad_px,
    )
    _WORKER_IMG_SIZE = image_size
    _WORKER_MODE = mode
    if mode == "retinaface":
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"], allowed_modules=["detection"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _WORKER_FACE_APP = app


def _process_one(task: Tuple[str, str, str]) -> Tuple[str, str, np.ndarray | None]:
    src_path, dst_img_path, dst_lm_path = task
    img_bgr = cv2.imread(src_path)
    if img_bgr is None:
        return "read_error", dst_lm_path, None

    if _WORKER_MODE == "retinaface" and _WORKER_FACE_APP is not None:
        from insightface.utils.face_align import norm_crop
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        faces = _WORKER_FACE_APP.get(rgb)
        if faces:
            best = max(faces, key=lambda f: f.det_score)
            aligned_rgb = norm_crop(rgb, landmark=best.kps, image_size=_WORKER_IMG_SIZE)
        else:
            aligned_rgb = cv2.resize(rgb, (_WORKER_IMG_SIZE, _WORKER_IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != _WORKER_IMG_SIZE or rgb.shape[1] != _WORKER_IMG_SIZE:
            aligned_rgb = cv2.resize(rgb, (_WORKER_IMG_SIZE, _WORKER_IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        else:
            aligned_rgb = rgb

    dst_img = Path(dst_img_path)
    dst_lm = Path(dst_lm_path)
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lm.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(dst_img), cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    landmarks, status = _WORKER_EXTRACTOR.extract(aligned_rgb)
    np.save(str(dst_lm), landmarks)
    valid_sample = landmarks if status != "fallback" else None
    return status, dst_lm_path, valid_sample


def prepare_split(
    raf_root: Path,
    split: str,
    image_size: int,
    mode: str,
    min_conf: float,
    pad_px: int,
    workers: int,
) -> Tuple[dict, List[np.ndarray], List[str]]:
    src_base = raf_root / split
    dst_img_base = raf_root / f"{split}_aligned"
    dst_lm_base = raf_root / "landmarks" / split
    supported = {".jpg", ".jpeg", ".png", ".bmp"}

    tasks: List[Tuple[str, str, str]] = []
    for cls_dir in sorted(src_base.iterdir()):
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in supported:
                continue
            out_img = dst_img_base / cls_dir.name / img_path.name
            out_lm = dst_lm_base / cls_dir.name / f"{img_path.stem}.npy"
            tasks.append((str(img_path), str(out_img), str(out_lm)))

    stats = {"total": len(tasks), "direct": 0, "pad_rescue": 0, "fallback": 0, "read_error": 0}
    valid_lms: List[np.ndarray] = []
    fallback_paths: List[str] = []

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(min_conf, pad_px, image_size, mode),
    ) as pool:
        for status, lm_path, valid_arr in tqdm(
            pool.map(_process_one, tasks, chunksize=32),
            total=len(tasks),
            desc=f"Preparing {split}",
        ):
            stats[status] = stats.get(status, 0) + 1
            if valid_arr is not None:
                valid_lms.append(valid_arr)
            elif status == "fallback":
                fallback_paths.append(lm_path)

    return stats, valid_lms, fallback_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 224x224 images and dual-coord (68, 6) landmarks")
    parser.add_argument("--root", type=str, default=str(Path(__file__).resolve().parent.parent / "raf_db"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--mode", type=str, default="resize_aligned", choices=["resize_aligned", "retinaface"])
    parser.add_argument("--min-conf", type=float, default=0.30)
    parser.add_argument("--pad-px", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    raf_root = Path(args.root)

    # Train split first so mean_landmarks.npy comes strictly from training images
    tr_stats, tr_valid, tr_fb_paths = prepare_split(
        raf_root, "train", args.image_size, args.mode, args.min_conf, args.pad_px, args.workers
    )
    mean_lm = np.mean(np.stack(tr_valid, axis=0), axis=0).astype(np.float32)
    mean_lm[:, 5] = 0.0  # Template always marks valid_flag=0.0 when used as fallback
    mean_path = raf_root / "landmarks" / "mean_landmarks.npy"
    np.save(str(mean_path), mean_lm)

    te_stats, _, te_fb_paths = prepare_split(
        raf_root, "test", args.image_size, args.mode, args.min_conf, args.pad_px, args.workers
    )

    # Populate mean_landmarks (with valid_flag=0.0) into all fallback .npy caches
    for p in tr_fb_paths + te_fb_paths:
        np.save(p, mean_lm)

    print(f"\nCompleted in {time.time() - t0:.1f}s")
    print(f"Train stats: {tr_stats}")
    print(f"Test  stats: {te_stats}")
    print(f"Saved train mean fallback template: {mean_path}")


if __name__ == "__main__":
    main()
