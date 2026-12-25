"""
sim_server.py — Localhost FastAPI server bridging Airmouse-Visionshield-main
with the real Python YOLO + YuNet/SFace + Dijkstra/Explore2D simulation stack.

Run from drone_work root or Airmouse-Visionshield-main:
    py -3.14 Airmouse-Visionshield-main/local_sim/sim_server.py
Then open:
    http://localhost:8000
"""

from __future__ import annotations
import base64
import glob
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

APP_DIR = Path(__file__).resolve().parents[1]
WORK_DIR = APP_DIR.parent
SIM_DIR = WORK_DIR / "sim"
if SIM_DIR.exists() and str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

# Load models lazily so startup is instant
_MODELS: Dict[str, Any] = {
    "ready": False,
    "yolo_person": None,
    "yolo_mannequin": None,
    "yolo_sard": None,
    "yunet": None,
    "sface": None,
    "gallery_names": [],
    "gallery_embs": [],
    "errors": [],
}

DISPLAY_NAMES = {"Upasona": "Person 1", "Mother": "Person 2", "Srijita": "Person 3"}


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).flatten()
    return v / (np.linalg.norm(v) + 1e-9)


def _init_models() -> None:
    if _MODELS["ready"]:
        return
    _MODELS["ready"] = True
    try:
        from ultralytics import YOLO
        for key, rel in [
            ("yolo_person", "yolov8n.pt"),
            ("yolo_mannequin", "models/mannequin.pt"),
            ("yolo_sard", "models/sard_person.pt"),
        ]:
            p = WORK_DIR / rel
            if p.exists():
                _MODELS[key] = YOLO(str(p))
    except Exception as exc:
        _MODELS["errors"].append(f"YOLO load error: {exc}")

    try:
        yunet_p = WORK_DIR / "models/face/face_detection_yunet_2023mar.onnx"
        sface_p = WORK_DIR / "models/face/face_recognition_sface_2021dec.onnx"
        if yunet_p.exists() and sface_p.exists():
            _MODELS["yunet"] = cv2.FaceDetectorYN.create(str(yunet_p), "", (320, 240), 0.78, 0.3, 5000)
            _MODELS["sface"] = cv2.FaceRecognizerSF.create(str(sface_p), "")
            for npy in sorted(glob.glob(str(WORK_DIR / "data/faces/*.npy"))):
                arr = np.load(npy).astype(np.float32)
                if arr.ndim == 2 and arr.shape[1] == 128 and len(arr) >= 3:
                    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
                    raw_name = Path(npy).stem
                    _MODELS["gallery_names"].append(DISPLAY_NAMES.get(raw_name, raw_name))
                    _MODELS["gallery_embs"].append(arr)
    except Exception as exc:
        _MODELS["errors"].append(f"Face load error: {exc}")


app = FastAPI(title="NIDAR AirMouse Localhost Simulation Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> JSONResponse:
    _init_models()
    return JSONResponse({
        "ok": True,
        "backend": "python-local",
        "yolo_person": _MODELS["yolo_person"] is not None,
        "yolo_mannequin": _MODELS["yolo_mannequin"] is not None,
        "yolo_sard": _MODELS["yolo_sard"] is not None,
        "face_yunet_sface": _MODELS["yunet"] is not None and _MODELS["sface"] is not None,
        "enrolled_faces": _MODELS["gallery_names"],
        "errors": _MODELS["errors"],
    })


@app.post("/api/detect")
async def detect_frame(request: Request) -> JSONResponse:
    """
    Runs real Python YOLO + YuNet/SFace on the AirMouse drone's onboard camera image.
    Input JSON: { "image_b64": "data:image/jpeg;base64,...", "conf": 0.35 }
    """
    _init_models()
    payload = await request.json()
    b64 = payload.get("image_b64", "")
    conf = float(payload.get("conf", 0.35))
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"detections": [], "faces": [], "error": "invalid image"}, status_code=400)

    h, w = img.shape[:2]
    detections: List[Dict[str, Any]] = []

    if _MODELS["yolo_person"] is not None:
        res = _MODELS["yolo_person"].predict(img, imgsz=320, conf=conf, classes=[0], verbose=False)[0]
        for box, sc in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            detections.append({
                "label": "Person",
                "source": "yolov8n",
                "conf": round(float(sc), 3),
                "box": [round(float(v), 1) for v in box],
            })

    if _MODELS["yolo_mannequin"] is not None:
        res_m = _MODELS["yolo_mannequin"].predict(img, imgsz=320, conf=max(0.38, conf), verbose=False)[0]
        for box, sc in zip(res_m.boxes.xyxy.tolist(), res_m.boxes.conf.tolist()):
            detections.append({
                "label": "Mannequin",
                "source": "mannequin.pt",
                "conf": round(float(sc), 3),
                "box": [round(float(v), 1) for v in box],
            })

    if _MODELS["yolo_sard"] is not None:
        res_s = _MODELS["yolo_sard"].predict(img, imgsz=320, conf=max(0.35, conf), verbose=False)[0]
        for box, cls_id, sc in zip(res_s.boxes.xyxy.tolist(), res_s.boxes.cls.tolist(), res_s.boxes.conf.tolist()):
            posture = _MODELS["yolo_sard"].names.get(int(cls_id), "person")
            if posture != "not_defined":
                detections.append({
                    "label": f"Survivor ({posture})",
                    "source": "sard_person.pt",
                    "conf": round(float(sc), 3),
                    "box": [round(float(v), 1) for v in box],
                })

    faces_out: List[Dict[str, Any]] = []
    if _MODELS["yunet"] is not None and _MODELS["sface"] is not None:
        _MODELS["yunet"].setInputSize((w, h))
        _, faces = _MODELS["yunet"].detect(img)
        if faces is not None:
            for f in faces:
                if float(f[-1]) < 0.78:
                    continue
                fx, fy, fw, fh = [float(v) for v in f[:4]]
                label = "Face"
                best_sim = 0.0
                if _MODELS["gallery_embs"]:
                    aligned = _MODELS["sface"].alignCrop(img, f)
                    feat = _unit(_MODELS["sface"].feature(aligned))
                    for gname, garr in zip(_MODELS["gallery_names"], _MODELS["gallery_embs"]):
                        sims = np.sort(garr @ feat)[::-1]
                        sc = float(np.mean(sims[:3]))
                        if sc > best_sim:
                            best_sim = sc
                            if sc >= 0.45:
                                label = gname
                faces_out.append({
                    "label": label,
                    "score": round(float(best_sim), 3),
                    "det_conf": round(float(f[-1]), 3),
                    "box": [round(fx, 1), round(fy, 1), round(fx + fw, 1), round(fy + fh, 1)],
                })

    return JSONResponse({
        "width": w,
        "height": h,
        "detections": detections,
        "faces": faces_out,
    })


app.mount("/", StaticFiles(directory=str(APP_DIR), html=True), name="static")


if __name__ == "__main__":
    print("Serving NIDAR AirMouse Simulation at http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
