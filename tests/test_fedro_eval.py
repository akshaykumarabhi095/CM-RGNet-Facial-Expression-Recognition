"""Unit and end-to-end pipeline verification for FED-RO preparation and evaluation."""

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.eval_fedro import FEDRODataset, resolve_fedro_label


def test_label_mapping_and_ast() -> None:
    expected = {
        "surprise": 0, "SU": 0, "surprised": 0,
        "fear": 1, "FE": 1, "fearful": 1,
        "disgust": 2, "DI": 2, "disgusted": 2,
        "happy": 3, "Happiness": 3, "ha": 3,
        "sad": 4, "sadness": 4, "SA": 4,
        "angry": 5, "Anger": 5, "AN": 5,
        "neutral": 6, "neural": 6, "NE": 6,
    }
    for tok, exp_id in expected.items():
        assert resolve_fedro_label(tok) == exp_id, f"Mismatch for {tok}"

    assert resolve_fedro_label("1", scheme="rafdb_1based") == 0
    assert resolve_fedro_label("7", scheme="rafdb_1based") == 6
    assert resolve_fedro_label("0", scheme="fer2013_0based") == 5  # Angry -> Anger
    assert resolve_fedro_label("5", scheme="fer2013_0based") == 0  # Surprise -> Surprise

    try:
        resolve_fedro_label("0", scheme="auto")
        raise AssertionError("Expected ValueError for ambiguous numeric label under auto scheme")
    except ValueError:
        pass

    # Runtime AST purity test on evaluation/eval_fedro.py
    forbidden = {"cv2", "mediapipe", "insightface", "torch_geometric"}
    src = (ROOT / "evaluation" / "eval_fedro.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in forbidden:
                    found.add(top)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in forbidden:
                found.add(top)
    assert not found, f"Forbidden runtime imports in eval_fedro.py: {found}"
    print("[PASS] Label mapping + pure-runtime AST check")


def test_end_to_end_pipeline() -> None:
    folders = ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw_fedro" / "FED-RO"
        prep_dir = tmp_path / "prepared_fedro"
        out_dir = tmp_path / "eval_out"

        sample_src_dir = ROOT / "raf_db" / "test"
        for idx, cls_name in enumerate(folders):
            d = raw_dir / cls_name
            d.mkdir(parents=True, exist_ok=True)
            dst = d / f"sample_{idx:02d}.jpg"
            cls_dir = sample_src_dir / str(idx + 1)
            real_candidates = sorted(cls_dir.glob("*.jpg")) if cls_dir.exists() else []
            if real_candidates:
                shutil.copy2(real_candidates[0], dst)
            else:
                arr = np.full((120, 120, 3), 40 + idx * 25, dtype=np.uint8)
                Image.fromarray(arr).save(dst)

        # 1. Test prepare_fedro.py when cv2 + mediapipe are installed (skip prep subprocess only if unavailable)
        try:
            import cv2  # noqa: F401
            import mediapipe  # noqa: F401
            has_prep_deps = True
        except Exception:
            has_prep_deps = False

        if has_prep_deps:
            cmd_prep = [
                sys.executable,
                str(ROOT / "scripts" / "prepare_fedro.py"),
                "--raw-root", str(tmp_path / "raw_fedro"),
                "--out-root", str(prep_dir),
                "--mode", "auto",
            ]
            subprocess.run(cmd_prep, check=True)
            manifest = json.loads((prep_dir / "fedro_manifest.json").read_text(encoding="utf-8"))
            assert manifest["num_samples"] == 7
            ds = FEDRODataset(prep_dir)
            assert len(ds) == 7
            item = ds[0]
            assert item["landmarks"].shape == (68, 6)
            print(f"[PASS] prepare_fedro.py: align={manifest['alignment_stats']} lm={manifest['landmark_stats']}")
            fedro_eval_target = prep_dir
        else:
            ds = FEDRODataset(raw_dir)
            assert len(ds) == 7
            fedro_eval_target = raw_dir
            print("[PASS] FEDRODataset raw folder fallback (cv2/mediapipe not in isolated sandbox)")

        # 2. Test eval_fedro.py across saved Option B + Option C checkpoints if present locally
        candidates = [
            ("optB_A1", ROOT / "results" / "results_option_b" / "A1_image_only_s42" / "best_model.pth"),
            ("optB_A5", ROOT / "results" / "results_option_b" / "A5_full_s42" / "best_model.pth"),
            ("optC_A5", ROOT / "results" / "results_option_c" / "outputs" / "optC_A5_s42" / "best_model.pth"),
        ]
        available = [f"{name}={p}" for name, p in candidates if p.exists()]
        if available:
            cmd_eval = [
                sys.executable,
                str(ROOT / "evaluation" / "eval_fedro.py"),
                "--fedro-root", str(fedro_eval_target),
                "--save-dir", str(out_dir),
                "--batch-size", "4",
                "--tta",
                "--checkpoints", *available,
            ]
            subprocess.run(cmd_eval, check=True)
            metrics = json.loads((out_dir / "fedro_eval_metrics.json").read_text(encoding="utf-8"))
            for spec in available:
                name = spec.split("=", 1)[0]
                ck = metrics["checkpoints"][name]
                if ck["meta"]["image_only"]:
                    assert set(ck["modes"].keys()) == {"image_only"}
                else:
                    assert set(ck["modes"].keys()) == {"learned", "forced_ones", "forced_zeros"}
                    assert ck["modes"]["learned"]["per_region_r_hat_all"] is not None
            print(f"[PASS] eval_fedro.py --tta verified on checkpoints: {[s.split('=')[0] for s in available]}")
        else:
            print("[INFO] No local checkpoints found; skipping eval_fedro subprocess checkpoint load")


if __name__ == "__main__":
    test_label_mapping_and_ast()
    test_end_to_end_pipeline()
    print("ALL FED-RO PIPELINE TESTS PASSED")
