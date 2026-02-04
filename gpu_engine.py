import os
import time
import base64
import logging
import sqlite3
import numpy as np
import cv2
import torch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from ultralytics import YOLO
from insightface.app import FaceAnalysis
from database import get_all_face_data

from logger_config import get_logger
import traceback


# ===================== LOGGING =====================

log = get_logger("gpu_engine", "gpu_engine.log")


# ===================== CONFIG =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

YOLO_MODEL_PATH = "models/yolov8n-face.pt"
IMG_SIZE = 640
YOLO_CONF = 0.2

MIN_FACE_SIZE = 20
MAX_FACE_SIZE = 1000
MAX_YAW_ANGLE = 50.0

SIM_THRESHOLD = 0.30
EMBED_DIM = 512

# ===================== FASTAPI =====================
app = FastAPI(title="Face Recognition GPU Engine")

# ===================== LOAD YOLO =====================
log.info("Loading YOLO face detector...")
yolo = YOLO(YOLO_MODEL_PATH)
yolo.to(DEVICE)
log.info(f"YOLO running on {DEVICE.upper()}")

# ===================== LOAD INSIGHTFACE =====================
log.info("Loading InsightFace buffalo_s...")
insight_app = FaceAnalysis(name="buffalo_s")
insight_app.prepare(ctx_id=0 if DEVICE=="cuda" else -1, det_size=(IMG_SIZE, IMG_SIZE))
log.info("InsightFace model ready")

# ===================== SQLITE =====================
DB_PATH = "DB/face_recognition.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# ===================== LOAD FACE DATABASE =====================
face_ids, face_names, face_encodings = get_all_face_data(cursor)
face_encodings = [f.astype(np.float32) / (np.linalg.norm(f)+1e-6) for f in face_encodings]

log.info(f"Loaded {len(face_ids)} faces from DB for recognition")

# ===================== UTILS =====================
def iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2]-a[0])*(a[3]-a[1])
    areaB = (b[2]-b[0])*(b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

def search_embedding(q):
    """Search the embedding against loaded face_encodings"""
    if not face_encodings:
        return "Unknown", "unknown", 0.0, ""

    sims = np.array([np.dot(q, f) for f in face_encodings])
    idx = np.argmax(sims)
    if sims[idx] >= SIM_THRESHOLD:
        return face_names[idx], "employee", float(sims[idx]), face_ids[idx]
    return "Unknown", "unknown", float(sims[idx]), ""

# ===================== API MODELS =====================
class FrameRequest(BaseModel):
    frame_b64: str

class Detection(BaseModel):
    bbox: list[float]
    name: str
    category: str
    similarity: float
    person_id: str

class FrameResponse(BaseModel):
    detections: list[Detection]

# ===================== PROCESS =====================
@app.post("/process", response_model=FrameResponse)
async def process_frame(req: FrameRequest):
    log.info("📥 /process called")
    log.info(f"Payload size (b64 chars): {len(req.frame_b64)}")
    start = time.time()
    try:
        raw = base64.b64decode(req.frame_b64)
        log.info(f"Decoded image bytes: {len(raw)}")

        frame = cv2.imdecode(
            np.frombuffer(raw, np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            log.error("❌ OpenCV failed to decode frame")
            raise ValueError("Invalid image")


        yolo_res = yolo(frame, conf=YOLO_CONF, verbose=False)[0]
        log.info(f"YOLO faces detected: {len(yolo_res.boxes)}")

        insight_faces = insight_app.get(frame)
        log.info(f"InsightFace faces detected: {len(insight_faces)}")


        detections = []

        for box in yolo_res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            w, h = x2 - x1, y2 - y1
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                continue
            if w > MAX_FACE_SIZE or h > MAX_FACE_SIZE:
                continue

            yolo_box = [x1, y1, x2, y2]

            best_face = None
            best_iou = 0.0

            for f in insight_faces:
                fb = list(map(int, f.bbox))
                score = iou(yolo_box, fb)
                if score > best_iou:
                    best_iou = score
                    best_face = f

            if best_face is None or best_iou < 0.3:
                continue

            if best_face.pose is not None:
                pitch, yaw, roll = best_face.pose
                if abs(yaw) > MAX_YAW_ANGLE:
                    continue

            emb = best_face.embedding.astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb /= norm
            else:
                continue

            name, cat, sim, pid = search_embedding(emb)

            log.info(
                    f"Match → name={name}, sim={sim:.3f}, "
                    f"cat={cat}, person_id={pid}"
                )


            detections.append(Detection(
                bbox=[float(x1), float(y1), float(x2), float(y2)],
                name=name,
                category=cat,
                similarity=sim,
                person_id=pid
            ))

        log.info(f"Frame processed in {(time.time()-start)*1000:.2f} ms")
        return FrameResponse(detections=detections)

    except Exception as e:
        log.exception("Processing failed")
        raise HTTPException(status_code=500, detail=str(e))

# ===================== START =====================
if __name__ == "__main__":
    log.info("🚀 Starting GPU Face Engine on :8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
