import cv2
import numpy as np
import os
import requests
import base64
from datetime import datetime, timezone, timedelta
import time
import uuid
import threading
from queue import Queue
from dotenv import load_dotenv
import logging
import traceback
from logger_config import get_logger

load_dotenv()



# ===================== CONFIG =====================
RTSP_URL = os.getenv("RTSP_URL", "rtsp://admin:admin@123@192.168.1.115:554/cam/realmonitor?channel=1&subtype=1")
CAMERA_ID = os.getenv("CAMERA_ID","83dde245-5df6-4211-aa4d-cef91be9e9d11")  # Kato-BMS camera UUID
ENGINE_URL = os.getenv("ENGINE_URL", "http://localhost:8000/process")
PROCESS_EVERY_N_FRAMES = int(os.getenv("PROCESS_EVERY_N_FRAMES", "8"))
THRESHOLD = float(os.getenv("THRESHOLD", "0.3"))
SHOW_THRESHOLD = float(os.getenv("SHOW_THRESHOLD", "0.3"))
DEDUP_TIME_WINDOW_SECONDS = int(os.getenv("DEDUP_TIME_WINDOW_SECONDS", "30"))  # prevent multiple attendance logs
MAX_API_WORKERS = 3
ATTENDANCE_TYPE = os.getenv("ATTENDANCE_TYPE", "IN")  # default IN
API_KEY = os.getenv("API_KEY", "f75fc8f4826b21f23a1782354fe04532")
ATTENDANCE_API_URL = os.getenv("ATTENDANCE_API_URL", "https://kato-bms-api.surveillant.tech/api/v1/attendences")
GUI_AVAILABLE = os.getenv("GUI_AVAILABLE", "False").lower() in ["1", "true", "yes"]

# ===================== GUI =====================
WINDOW_NAME = f"Face Recognition Streamer - {CAMERA_ID}"
DISPLAY_WIDTH = int(os.getenv("DISPLAY_WIDTH", "960"))
DISPLAY_HEIGHT = int(os.getenv("DISPLAY_HEIGHT", "540"))


# ===================== LOGGING SETUP =====================

LOG_FILE = f"streamer_{ATTENDANCE_TYPE}_{CAMERA_ID}.log"

log = get_logger(
    name=f"streamer_{ATTENDANCE_TYPE}_{CAMERA_ID}",
    logfile=LOG_FILE
)


if GUI_AVAILABLE:
    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
    )
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    log.info("[GUI] Display available - GUI mode enabled")
else:
    log.info("[GUI] No display available - running in headless mode")

# ===================== DEDUPLICATION =====================
# Track last attendance time per person
attendance_dedup = {}
dedup_lock = threading.Lock()

# ===================== API THREAD QUEUE =====================
api_queue = Queue(maxsize=50)
shutdown_flag = threading.Event()
api_workers = []



import pytz
from datetime import datetime

# -----------------------------
# Helper to get current IST time
# -----------------------------
def get_indian_time():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    return now.strftime("%Y-%m-%d %H:%M:%S.%f %z")  # includes microseconds + timezone offset



def should_send_attendance(person_id: str) -> bool:
    """
    Prevent duplicate attendance events within deduplication window
    """
    if not person_id:
        return False

    current_time = time.time()
    with dedup_lock:
        last_time = attendance_dedup.get(person_id, 0)
        if current_time - last_time >= DEDUP_TIME_WINDOW_SECONDS:
            attendance_dedup[person_id] = current_time
            return True
        else:
            log.info(f"[DEDUP] Suppressed duplicate attendance for {person_id[:8]}... "
                     f"(last {int(current_time - last_time)}s ago)")
            return False
        

def send_attendance_api(person_id: str, person_name: str, detected_time: str, face_image: np.ndarray = None):
    """
    Send attendance to Kato-BMS API
    """
    headers = {
        "Authorization": f"API_KEY {API_KEY}",
    }

    data = {
        "camera_id": CAMERA_ID,
        "person_id": person_id,
        "name": person_name,
        "attendance_type": ATTENDANCE_TYPE,
        "entry_time": detected_time  # API expects 'entry_time'
    }

    files = {}
    if face_image is not None:
        success, buffer = cv2.imencode(".jpg", face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if success:
            files['entry_photo_file'] = ('image.jpg', buffer.tobytes(), 'image/jpeg')

    log.info(f"[API PAYLOAD] data={data}")
    log.info(f"[API PAYLOAD] files={list(files.keys())}")





    try:
        log.info(f"Sending payload → {data}")
        log.info(f"Sending files → {list(files.keys())}")
        response = requests.post(
            ATTENDANCE_API_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=10
        )
        if response.status_code in [200, 201]:
            log.info(
                f"[API SUCCESS] {response.status_code} | "
                f"person_id={person_id[:8]} | name={person_name}"
            )
        else:
            log.error(
                f"[API ERROR] {response.status_code} | "
                f"Response={response.text} | Payload name='{person_name}'"
            )
    except Exception:
        log.exception("[API EXCEPTION] Failed to send attendance")



def api_worker():
    while not shutdown_flag.is_set():
        try:
            task = api_queue.get(timeout=1)
            if task is None:
                break
            person_id, person_name, detected_time, face_image = task
            send_attendance_api(person_id, person_name, detected_time, face_image)
            api_queue.task_done()
        except Exception as e:
            log.error(f"[API Worker] Exception: {e}")
            continue


# Start API worker threads
for i in range(MAX_API_WORKERS):
    worker = threading.Thread(target=api_worker, daemon=True, name=f"API-Worker-{i+1}")
    worker.start()
    api_workers.append(worker)
log.info(f"[API] Started {MAX_API_WORKERS} API worker thread(s)")

# ===================== RTSP CAPTURE =====================
def open_capture():
    log.info(f"[RTSP] Attempting to open stream: {RTSP_URL}")

    # ---------- FFmpeg low-latency options (ffplay equivalent) ----------
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|"
        # "fflags;nobuffer|"
        # "flags;low_delay|"
        # "analyzeduration;0|"
        # "probesize;32"
    )

    # ---------- Local webcam fallback ----------
    if RTSP_URL in ["0", None, ""]:
        log.info("[RTSP] Opening local webcam (0)")
        cap = cv2.VideoCapture(0)
        return cap if cap.isOpened() else None

    # ---------- HTTP / recordings ----------
    if RTSP_URL.startswith(("http://", "https://")) or ("recordings" in RTSP_URL):
        log.info("[RTSP] Opening HTTP/HTTPS stream")
        cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
        return cap if cap.isOpened() else None

    url = RTSP_URL
    cap = None

    # ---------- Try FFmpeg backend (3 attempts) ----------
    for attempt in range(1, 4):
        log.info(f"[RTSP] Open attempt {attempt}/3 using FFmpeg backend...")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        if cap.isOpened():
            break

        log.warning("[RTSP] FFmpeg backend failed, retrying...")
        cap.release()
        time.sleep(2)

    # ---------- Fallback ----------
    if not cap or not cap.isOpened():
        log.warning("[RTSP] Falling back to CAP_ANY backend...")
        cap = cv2.VideoCapture(url, cv2.CAP_ANY)

    if not cap.isOpened():
        log.error("[RTSP] FAILED to open RTSP stream with OpenCV.")
        cap.release()
        return None

    # ---------- Low-latency tuning ----------
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Optional timeout support (depends on OpenCV build)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000)
    except Exception as e:
        log.debug(f"[RTSP] Timeout props not supported: {e}")

    # ---------- Stream info ----------
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_str = f"{fps:.1f}" if fps and fps > 0 else "unknown"

    log.info(f"[RTSP] SUCCESS! Stream opened: {w}x{h} @ {fps_str} FPS")

    return cap

# ===================== FRAME ENCODING =====================
def encode_frame(frame):
    _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(buffer).decode('utf-8')

# ===================== MAIN STREAM LOOP =====================
cap = None
frame_id = 0
last_results = []
last_frame_time = time.time()
STREAM_TIMEOUT_SECONDS = 10

log.info("="*60)
log.info("[STREAMER] Starting Face Recognition Streamer...")
log.info(f"[CONFIG] RTSP_URL = {RTSP_URL}")
log.info(f"[CONFIG] ENGINE_URL = {ENGINE_URL}")
log.info(f"[CONFIG] Processing every {PROCESS_EVERY_N_FRAMES} frames")
log.info(f"[CONFIG] Deduplication time window: {DEDUP_TIME_WINDOW_SECONDS} seconds")
log.info(f"[CONFIG] Attendance API: {ATTENDANCE_API_URL}")
log.info("="*60)

while True:
    # Reconnect logic
    if cap is None or not cap.isOpened():
        if cap:
            cap.release()
        cap = open_capture()
        if cap:
            last_frame_time = time.time()
        else:
            log.warning("[RTSP] Retrying in 5 seconds...")
            time.sleep(5)
        continue

    ret, frame = cap.read()
    if not ret:
        log.error("[RTSP] Failed to read frame, reconnecting...")
        cap.release()
        cap = None
        last_results = []
        last_frame_time = time.time()
        continue

    frame_id += 1
    last_frame_time = time.time()

    # Send frame to GPU engine every N frames
    if frame_id % PROCESS_EVERY_N_FRAMES == 0:
        try:
            frame_b64 = encode_frame(frame)
            log.info(
                    f"[ENGINE] Sending frame → size={len(frame_b64)} chars"
                )
            response = requests.post(
                ENGINE_URL,
                json={"frame_b64": frame_b64},
                timeout=10
            )
            del frame_b64
            if response.status_code == 200:
                data = response.json()
                last_results = data.get("detections", [])
            else:
                log.error(
                    f"[ENGINE ERROR] status={response.status_code} "
                    f"response={response.text}"
                )

                last_results = []
        except Exception as e:
            log.error(f"[ENGINE] Request failed: {e}")
            last_results = []

    # Process detections
    display_frame = frame.copy()
    for det in last_results:
        if det["similarity"] < THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, det["bbox"])
        name = det.get("name", "").strip()
        person_id = det.get("person_id", "")

        if SHOW_THRESHOLD < det["similarity"]:
            color = (0, 255, 0)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_frame, f"{name} ({det['similarity']:.2f})",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Send attendance if person_id exists and dedup allows
        # When sending attendance
        if person_id and should_send_attendance(person_id):
            detected_time = datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat()
            person_name = det.get("name", "").strip()
            face_crop = frame[y1:y2, x1:x2]  # optional
            try:
                log.info(
                        f"[ATTENDANCE QUEUED] person_id={person_id[:8]} "
                        f"name='{person_name}' type={ATTENDANCE_TYPE}"
                    )

                api_queue.put_nowait((person_id, person_name, detected_time, face_crop))
            except:
                log.warning("[API] Queue full, skipping attendance event")

    if GUI_AVAILABLE:
        cv2.imshow(WINDOW_NAME, display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ===================== CLEANUP =====================
log.info("[CLEANUP] Shutting down...")
shutdown_flag.set()
for _ in api_workers:
    api_queue.put(None)
for worker in api_workers:
    worker.join()

if cap:
    cap.release()
if GUI_AVAILABLE:
    cv2.destroyAllWindows()

log.info("[DONE] Streamer stopped cleanly.")
