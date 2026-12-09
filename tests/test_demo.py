"""End-to-end API, Grad-CAM, FaceMesh, live frame, and video tests for @NEW/demo."""

import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from demo.app import app


def run_demo_tests() -> None:
    with TestClient(app) as client:
        r_idx = client.get("/", follow_redirects=True)
        assert r_idx.status_code == 200
        assert "FaRL-CMRGNet" in r_idx.text
        assert "face-result-template" in r_idx.text

        r_info = client.get("/api/info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["active"]["id"] == "optC_A5_clean"
        assert len(info["checkpoints"]) >= 1
        print(f"[PASS] /api/info -> active={info['active']['id']} checkpoints={len(info['checkpoints'])}")

        cand_dirs = [
            ROOT / "FED-RO_dataset" / "FED-RO_crop" / "happy",
            ROOT / "raf_db" / "test" / "4",
        ]
        sample_img = None
        for d in cand_dirs:
            if d.exists():
                imgs = sorted(d.glob("*.jpg"))
                if imgs:
                    sample_img = imgs[0]
                    break
        assert sample_img is not None

        # 1. /predict-multi (full visuals: original, FaceMesh, Grad-CAM, reliability)
        with open(sample_img, "rb") as f:
            r_multi = client.post("/predict-multi", files={"file": (sample_img.name, f, "image/jpeg")})
        assert r_multi.status_code == 200, r_multi.text
        multi = r_multi.json()
        assert len(multi["faces"]) == 1
        face = multi["faces"][0]
        assert abs(sum(face["probabilities"].values()) - 1.0) < 1e-3
        assert face["raw_face_b64"] and not face["raw_face_b64"].startswith("data:")
        assert face["cropped_face_b64"] and not face["cropped_face_b64"].startswith("data:")
        assert face["gradcam_b64"] and not face["gradcam_b64"].startswith("data:")
        assert face["reliability"] is not None
        print(
            f"[PASS] /predict-multi -> {face['prediction']} ({face['confidence']*100:.1f}%), "
            f"{face['inference_time_ms']} ms, reliability={ {k: round(v, 3) for k, v in face['reliability'].items()} }"
        )

        # 2. /predict-multi?live=true (fast webcam loop)
        with open(sample_img, "rb") as f:
            r_live = client.post("/predict-multi?live=true", files={"file": ("live.jpg", f, "image/jpeg")})
        assert r_live.status_code == 200, r_live.text
        live = r_live.json()
        assert len(live["faces"]) == 1 and "gradcam_b64" not in live["faces"][0]
        print(f"[PASS] /predict-multi?live=true -> {live['faces'][0]['prediction']} ({live['faces'][0]['inference_time_ms']} ms)")

        # 3. /predict (single-face endpoint)
        with open(sample_img, "rb") as f:
            r_single = client.post("/predict", files={"file": (sample_img.name, f, "image/jpeg")})
        assert r_single.status_code == 200 and "prediction" in r_single.json()
        print("[PASS] /predict single-face parity")

        # 4. /predict-video + /download-video/{id}
        frame_bgr = cv2.imread(str(sample_img))
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "tiny.mp4"
            vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (frame_bgr.shape[1], frame_bgr.shape[0]))
            for _ in range(4):
                vw.write(frame_bgr)
            vw.release()
            with open(vid_path, "rb") as vf:
                r_vid = client.post("/predict-video", files={"file": ("tiny.mp4", vf, "video/mp4")})
            assert r_vid.status_code == 200, r_vid.text
            vid_res = r_vid.json()
            assert vid_res["video_url"].startswith("/download-video/")
            r_dl = client.get(vid_res["video_url"])
            assert r_dl.status_code == 200 and len(r_dl.content) > 100
            # Remove test output artifact from demo/temp_videos/
            vid_id = vid_res["video_url"].rsplit("/", 1)[-1]
            out_tmp = ROOT / "demo" / "temp_videos" / f"output_{vid_id}.mp4"
            if out_tmp.exists():
                out_tmp.unlink()
            print(f"[PASS] /predict-video + download -> dist={vid_res['emotion_distribution']}")

        # 5. Hot-switch checkpoint
        if any(c["id"] == "optD_A5_best" for c in info["checkpoints"]):
            r_sw = client.post("/api/model", json={"checkpoint_id": "optD_A5_best"})
            assert r_sw.status_code == 200 and r_sw.json()["active"]["id"] == "optD_A5_best"
            print("[PASS] /api/model hot-switch -> optD_A5_best")

    print("ALL DEMO UI & API TESTS PASSED!")


if __name__ == "__main__":
    run_demo_tests()
