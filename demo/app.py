"""FastAPI backend matching the original multi-face/webcam/video UI for FaRL-CMRGNet."""

from contextlib import asynccontextmanager
import os
import sys
import uuid
from pathlib import Path
from typing import Optional
import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.inference import CMRGNetDemoEngine, discover_checkpoints

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMP_DIR = Path(__file__).resolve().parent / "temp_videos"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

_engine: Optional[CMRGNetDemoEngine] = None


def get_engine() -> CMRGNetDemoEngine:
    global _engine
    if _engine is None:
        _engine = CMRGNetDemoEngine(checkpoint_path=os.environ.get("CHECKPOINT_PATH") or None)
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    eng = get_engine()
    print(f"[FaRL-CMRGNet Demo] Ready on {eng.device} | Checkpoint: {eng.active_meta['label']}")
    yield


app = FastAPI(title="FaRL-CMRGNet Inference Demo", version="4.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ModelSelectRequest(BaseModel):
    checkpoint_id: str


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Invalid image file format.")
    return img_bgr


@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


@app.get("/api/info")
async def api_info():
    eng = get_engine()
    return {"active": eng.active_meta, "checkpoints": discover_checkpoints()}


@app.post("/api/model")
async def switch_model(req: ModelSelectRequest):
    eng = get_engine()
    catalog = discover_checkpoints()
    match = next((c for c in catalog if c["id"] == req.checkpoint_id or c["path"] == req.checkpoint_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Checkpoint '{req.checkpoint_id}' not found.")
    meta = eng.load_checkpoint(match["path"])
    return {"status": "ok", "active": meta}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Single-face prediction with FaceMesh landmarks and Grad-CAM."""
    try:
        img_bgr = _decode_image_bytes(await file.read())
        result = get_engine().predict_single(img_bgr, use_tta=True)
        if "error" in result:
            return JSONResponse(status_code=400, content={"error": result["error"]})
        return result
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.post("/predict-multi")
async def predict_multi(file: UploadFile = File(...), live: bool = Query(False)):
    """Multi-face prediction (set live=true for low-latency webcam frame overlay)."""
    try:
        img_bgr = _decode_image_bytes(await file.read())
        result = get_engine().predict_multi_face(
            img_bgr,
            use_tta=(not live),
            include_visuals=(not live),
            allow_center_fallback=(not live),
        )
        if "error" in result and not result.get("faces"):
            return JSONResponse(status_code=400, content={"error": result["error"]})
        return result
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    """Annotate an uploaded video file frame-by-frame and return summary statistics."""
    video_id = str(uuid.uuid4())[:8]
    input_path = str(TEMP_DIR / f"input_{video_id}.mp4")
    output_path = str(TEMP_DIR / f"output_{video_id}.mp4")
    try:
        with open(input_path, "wb") as f:
            f.write(await file.read())

        result = get_engine().predict_video(input_path=input_path, output_path=output_path, frame_skip=3)
        if "error" in result:
            return JSONResponse(status_code=400, content={"error": result["error"]})

        return JSONResponse(content={
            "video_url": f"/download-video/{video_id}",
            "emotion_distribution": result.get("emotion_distribution", {}),
            "frame_stats": result.get("frame_stats", []),
        })
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


@app.get("/download-video/{video_id}")
async def download_video(video_id: str):
    """Serve the annotated output video file."""
    path = TEMP_DIR / f"output_{video_id}.mp4"
    if path.exists():
        return FileResponse(str(path), media_type="video/mp4", filename=f"cmrgnet_annotated_{video_id}.mp4")
    return JSONResponse(status_code=404, content={"error": "Video not found or already deleted."})


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting FaRL-CMRGNet Demo at http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
