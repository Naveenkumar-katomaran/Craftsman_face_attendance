import cv2
import numpy as np
from ultralytics import YOLO
import insightface
import mediapipe as mp
import uuid
import os
import sqlite3
import pickle
import time
import logging
import datetime
from collections import deque
import threading
from queue import Queue
import urllib.parse
import json
import requests
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, Body, Form
from fastapi.responses import JSONResponse
import uvicorn
from pathlib import Path
from PIL import Image
import pytz  # Add this to the import section

# module import
from initial_registration import register_initial_employees,check_face_exists,add_face_to_database
from database import setup_database,create_faces_directory,get_all_face_data,update_face_last_seen,create_person_entry_record
from exclusion import setup_exclusion_zones,load_exclusion_zones_config,is_face_in_exclusion_zone, build_roi_frame
from video_setup import initialize_video_optimized,initialize_chunked_video_writer
from landmarks import get_mediapipe_landmarks,draw_face_landmarks,analyze_face_pose_from_mediapipe
from fastapi_framework import app
from fastapi_framework import run_fastapi_server


# Load environment variables
import os
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()

# API endpoint configuration
# API_ENDPOINT = "https://triobrics-api.surveillant.tech/api/v1/attendences"
API_ENDPOINT = "https://kato-bms-api.surveillant.tech/api/v1/attendences"

# Configuration options
ENABLE_LANDMARK_VISUALIZATION = False  # Set to False to disable MediaPipe landmarks visualization
ENABLE_MEDIAPIPE_POSE_ANALYSIS = True  # Set to False to disable MediaPipe pose analysis in face validation
STORE_RECORDINGS = os.getenv('STORE_RECORDINGS', 'True')
DRAW_EXCLUSION_ZONES = os.getenv('DRAW_EXCLUSION_ZONES', 'True')


# Configure logging to file with absolute path
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
os.makedirs(log_dir, exist_ok=True)
log_path = os.path.join(log_dir, 'debug.log')

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_path, mode='a'),  # Write to debug.log file in absolute path
        logging.StreamHandler()  # Also keep console output for important messages
    ]
)

# Set console handler to only show WARNING and above to reduce terminal clutter
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.WARNING)
console_formatter = logging.Formatter('%(levelname)s: %(message)s')
console_handler.setFormatter(console_formatter)

# Configure file handler for detailed logging
file_handler = logging.FileHandler(log_path, mode='a')
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)

# Clear existing handlers and add our custom ones
logger = logging.getLogger()
logger.handlers.clear()
logger.addHandler(file_handler)
logger.addHandler(console_handler)

print(f"Face Recognition Debug Logging started - check {log_path} for detailed logs")

# Global variables for exclusion zones
exclusion_zones = []
drawing = False
start_point = None
temp_end_point = None
setup_frame = None

# Mouse callback function for drawing exclusion zones

# Initialize YOLOv8 face detection model
try:
    model = YOLO("yolov8n-face.pt")
    logging.info("YOLO model initialized successfully")
except Exception as e:
    logging.error(f"Failed to load YOLO model: {e}")
    raise

# Initialize InsightFace app
try:
    # Use buffalo_s for better performance, buffalo_l for better accuracy
    insightface_app = insightface.app.FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
    insightface_app.prepare(ctx_id=-1, det_size=(416, 416))  # Balanced size for performance and quality
    logging.info("InsightFace initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize InsightFace: {e}")
    logging.info("This might be the first run - InsightFace will download models automatically")
    raise

# Initialize MediaPipe Face Mesh for detailed landmarks
try:
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=10,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    logging.info("MediaPipe Face Mesh initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize MediaPipe Face Mesh: {e}")
    raise

# Global variables for tracking
unknown_counter = 1
camera_entry_records = {}
last_detection_results = None  # Store last detection results
last_detection_boxes = None
last_detection_confidences = None
last_processed_faces = []  # Store processed face results
last_face_encodings = {}  # Cache face encodings by box coordinates

# Add these global variables near the top of the file, after other global variables
active_video_processing = {}  # Dictionary to track active processing threads

# Add this global variable near the top of the file, after other global variables
stop_all_streams = False
    
def get_face_encoding(image, bbox):
    global last_face_encodings
    
    try:
        x1, y1, x2, y2 = map(int, bbox)
        box_key = f"{x1},{y1},{x2},{y2}"
        
        # Check cache first
        if box_key in last_face_encodings:
            return last_face_encodings[box_key]
            
        h, w = image.shape[:2]
        
        # Add padding for better recognition
        padding_x = int((x2-x1) * 0.2)  # Reduced padding to 20%
        padding_y = int((y2-y1) * 0.2)  # Reduced padding to 20%
        
        # Apply padding with bounds checking
        x1 = max(0, x1 - padding_x)
        y1 = max(0, y1 - padding_y)
        x2 = min(w, x2 + padding_x)
        y2 = min(h, y2 + padding_y)
            
        face_image = image[y1:y2, x1:x2]
        if face_image.size == 0:
            return None, None
            
        # Resize image if too small
        min_face_size = 168  # Balanced size for performance and quality
        if face_image.shape[0] < min_face_size or face_image.shape[1] < min_face_size:
            scale = min_face_size / min(face_image.shape[0], face_image.shape[1])
            face_image = cv2.resize(face_image, None, fx=scale, fy=scale)
        
        # Use InsightFace to get face embedding
        faces = insightface_app.get(face_image)
        if not faces or len(faces) == 0:
            # logging.info("FACE_ANGLE: No faces detected by InsightFace")
            return None, None
        
        # Get the face with highest confidence
        best_face = max(faces, key=lambda x: x.det_score)
        if best_face.det_score < 0.4:  # Increased confidence threshold
            # logging.info(f"FACE_ANGLE: Face confidence too low: {best_face.det_score:.3f}")
            return None, None
        
        # Check face pose/angle quality using both InsightFace and MediaPipe
        # pose_valid, pose_reason = is_face_pose_valid(best_face)
        # if not pose_valid:
        #     logging.info(f"FACE_ANGLE: ✗ REJECTED - {pose_reason}")
        #     return None, None
        
        result = (best_face.embedding, face_image)
        
        # Cache the result
        last_face_encodings[box_key] = result
            
        return result
    except Exception as e:
        logging.error(f"Error in face encoding: {e}")
        return None, None

def recognize_face(face_encodings, face_ids, encoding, tolerance=0.65, frame_number=0):  # Increased tolerance
    if not face_encodings:
        logging.info(f"FRAME {frame_number:05d}: No face encodings in database for recognition")
        return None
    try:
        similarities = []
        for i, face_encoding in enumerate(face_encodings):
            similarity = np.dot(encoding, face_encoding) / (np.linalg.norm(encoding) * np.linalg.norm(face_encoding))
            similarities.append(similarity)
        
        similarities = np.array(similarities)
        logging.info(f"FRAME {frame_number:05d}: SIMILARITIES: {similarities}")
        max_similarity_idx = np.argmax(similarities)
        best_similarity = similarities[max_similarity_idx]
        logging.info(f"FRAME {frame_number:05d}: BEST SIMILARITY: {best_similarity}")
        
        # Log top 3 similarities for debugging
        top_indices = np.argsort(similarities)[-3:][::-1]  # Top 3 in descending order
        top_similarities = [(similarities[i], face_ids[i]) for i in top_indices if i < len(face_ids)]
        
        
        # Simplified threshold system
        try:
            base_threshold = float(os.getenv("BASE_THRESHOLD", 0.34))
        except ValueError:
            logging.warning(f"Invalid BASE_THRESHOLD value. Using default 0.34")
            base_threshold = 0.34
        
        logging.info(f"Base threshold datatype: {type(base_threshold)}")
        logging.info(f"Base threshold value: {base_threshold}")

        if best_similarity > base_threshold:
            face_id = face_ids[max_similarity_idx]
            logging.info(f"FRAME {frame_number:05d}: RECOGNITION MATCH : Best similarity {best_similarity:.3f} > {base_threshold:.3f} → {face_id[:8]}")
            return face_id
        else:
            logging.info(f"FRAME {frame_number:05d}: RECOGNITION REJECT : Best similarity {best_similarity:.3f} < {base_threshold:.3f}")
            
    except Exception as e:
        logging.error(f"Error in face recognition: {e}")
    return None

def process_detection(
    frame, det, conf, conn, cursor,
    face_ids, face_names, face_encodings, face_id_to_name,camera_name, exclusion_zones=None, frame_number=0, is_live_stream=False
):
    """
    Process each detected face in a frame, handling recognition, and visualization.
    
    Args:
        frame: Current video frame
        det: Detection box coordinates [x1, y1, x2, y2]
        conf: Confidence score of the detection
        conn: Database connection
        cursor: Database cursor
        face_ids: List of known face IDs in the database
        face_names: List of names corresponding to face_ids
        face_encodings: List of face embeddings for known faces
        face_id_to_name: Dictionary mapping face IDs to names
        recognized_tracks: Set of track IDs that have been processed
        camera_name: Name/identifier of the camera
        exclusion_zones: List of regions to ignore detections
        frame_number: Current frame number for logging
        is_live_stream: Boolean indicating if processing a live RTSP stream
    """
    # Ensure exclusion_zones is always a list
    if exclusion_zones is None:
        exclusion_zones = []

    global unknown_counter, camera_entry_records
    
    # Initialize camera entry records if not exists
    if camera_name not in camera_entry_records:
        camera_entry_records[camera_name] = set()
    
    # Convert detection coordinates to integers
    raw_box = [int(det[0]), int(det[1]), int(det[2]), int(det[3])]
    
    # Skip processing if face is outside configured ROI zones (when they exist)
    if exclusion_zones and not is_face_in_exclusion_zone(raw_box, exclusion_zones):
        logging.info(f"FRAME {frame_number:05d}: FACE OUTSIDE ROI ZONES - skipping")
        return
    
    # Extract box dimensions for processing
    x1, y1, x2, y2 = raw_box
    face_width = x2 - x1
    face_height = y2 - y1
    face_id = None
    name = None
    color = (0, 0, 255)  # Default red for unknown faces
    
    # PART 1: HANDLE NEW OR UNRECOGNIZED TRACKS
    # Process tracks that are new or previously unrecognized
    logging.info(f"FRAME {frame_number:05d}: NEW Person - attempting recognition")

    # First attempt: Try to recognize the face
    encoding, face_img = get_face_encoding(frame, raw_box)
    if encoding is not None and face_img is not None:
        logging.info(f"--------------------------------RECOGNIZE FACE --------------------------------")
        logging.info(f"FRAME {frame_number:05d}: ENCODING: {encoding}")
        # Attempt face recognition
        face_id = recognize_face(face_encodings, face_ids, encoding, None, frame_number=frame_number)
        
        if face_id:  # Face was recognized
            # Update tracking information
            name = face_id_to_name.get(face_id)
            update_face_last_seen(conn, cursor, face_id)
            color = (0, 255, 255)  # Yellow for recognized faces
            logging.info(f"FRAME {frame_number:05d}: RECOGNITION SUCCESS - {name} (Face ID: {face_id})")
            print(f"✓ RECOGNIZED: {name} (Frame {frame_number})")
            
            # Create entry record if not exists
            create_person_entry_record(conn, cursor, face_id, name, camera_name, face_img)
        else:
            # If face is not recognized, mark as unknown
            name = "Unknown"
            color = (0, 0, 255)  # Red for unknown faces
            logging.info(f"FRAME {frame_number:05d}: UNRECOGNIZED FACE")
    else:
        # PART 2: HANDLE UNKNOWN FACES
        # Mark as unknown if face encoding couldn't be extracted
        logging.info(f"FRAME {frame_number:05d}: ENCODING FAILED - could not extract face encoding for recognition")
        name = "Unknown"
        color = (0, 0, 255)  # Red for unknown
        logging.info(f"FRAME {frame_number:05d}: Marked as Unknown")
        x1, y1, x2, y2 = raw_box
        
        # Add padding to the unknown face image
        h, w = frame.shape[:2]
        padding_x = int((x2 - x1) * 0.4)  # 20% horizontal padding
        padding_y = int((y2 - y1) * 0.4)  # 20% vertical padding
        
        # Calculate padded coordinates with bounds checking
        padded_x1 = max(0, x1 - padding_x)
        padded_y1 = max(0, y1 - padding_y)
        padded_x2 = min(w, x2 + padding_x)
        padded_y2 = min(h, y2 + padding_y)
        
        # Extract padded unknown face image
        unknown_face_img = frame[padded_y1:padded_y2, padded_x1:padded_x2]
        
        # post_unknown_person_data(camera_name, unknown_face_img, unknown_counter)
        unknown_counter += 1

    # PART 4: VISUALIZATION
    box_thickness = 2
    name_display = name
    
    # Draw bounding box and label on the frame
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
    text_size = cv2.getTextSize(name_display, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + text_size[0], y1), color, -1)
    cv2.putText(frame, name_display, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Extract and draw MediaPipe landmarks
    if ENABLE_LANDMARK_VISUALIZATION:
        try:
            logging.info(f"VISUALIZATION_DEBUG: Attempting landmark visualization for {name}")
            
            mp_landmarks, _ = get_mediapipe_landmarks(frame, raw_box)
            if mp_landmarks is not None:
                logging.info(f"VISUALIZATION_DEBUG: Got {len(mp_landmarks)} landmarks for visualization")
            else:
                logging.info(f"VISUALIZATION_DEBUG: No landmarks extracted for {name}")
            
            if mp_landmarks is not None:
                landmark_color = (0, 255, 0)    # Green for regular tracking
                landmark_thickness = 1
                status_prefix = "TRACKING"
                
                # Draw the landmarks on the frame
                frame = draw_face_landmarks(frame, mp_landmarks, color=landmark_color, thickness=landmark_thickness)
                
                # Analyze pose using MediaPipe for display
                mp_pose_valid, mp_pose_reason, mp_pose_info = analyze_face_pose_from_mediapipe(mp_landmarks)
                
                # Add pose information as text overlay near the face
                if mp_pose_info:
                    pose_text = f"{status_prefix} - Y:{mp_pose_info['yaw']:.1f} P:{mp_pose_info['pitch']:.1f} R:{mp_pose_info['roll']:.1f}"
                    pose_text_size = cv2.getTextSize(pose_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
                    
                    # Position pose text below the name
                    pose_y = y1 + 15
                    cv2.rectangle(frame, (x1, pose_y), (x1 + pose_text_size[0], pose_y + 18), (0, 0, 0), -1)
                    
                    # Use contrasting text color
                    text_color = (0, 255, 0) if mp_pose_valid else (0, 0, 255)
                    
                    cv2.putText(frame, pose_text, (x1, pose_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1)
                    
                    # Add landmark count with status
                    landmark_text = f"{status_prefix} Landmarks: {len(mp_landmarks)}"
                    cv2.putText(frame, landmark_text, (x1, pose_y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.35, landmark_color, 1)
                
                logging.info(f"FRAME {frame_number:05d}: LANDMARKS - {name} has {len(mp_landmarks)} MediaPipe landmarks (TRACKING)")
            else:
                logging.info(f"VISUALIZATION_DEBUG: No landmarks available for {name} - visualization skipped")
                logging.info(f"FRAME {frame_number:05d}: LANDMARKS - {name} no MediaPipe landmarks detected")
        except Exception as e:
            logging.info(f"VISUALIZATION_DEBUG: Exception in landmark visualization for {name}: {e}")
            logging.info(f"Error processing MediaPipe landmarks for {name}: {e}")

def process_video(source=0, output_path="output.mp4", output_dir="outputs", camera_name=None):
    global stop_all_streams
    
    try:
        # Extract camera name from source if not provided
        if camera_name is None:
            if isinstance(source, str) and source.startswith(('rtsp://', 'rtmp://', 'http://')):
                # Extract IP and create meaningful camera name
                parsed = urllib.parse.urlparse(source)
                if parsed.hostname:
                    # Extract IP and create meaningful camera name
                    ip_parts = parsed.hostname.split('.')
                    if len(ip_parts) >= 4:
                        camera_name = f"Camera_{ip_parts[2]}_{ip_parts[3]}"  # e.g., Camera_1_135 or Camera_1_145
                    else:
                        camera_name = f"Camera_{parsed.hostname}"
                else:
                    camera_name = "Camera_Unknown"
            else:
                camera_name = "Camera_Local"
        
        conn, cursor = setup_database()
        try:
            create_faces_directory()
            face_ids, face_names, face_encodings = get_all_face_data(cursor)
            face_id_to_name = dict(zip(face_ids, face_names))
            print(f"📚 Loaded {face_id_to_name} faces from database")
            logging.info(f"Face Encodings: {face_encodings}")
            
            cap, frame_width, frame_height, fps = initialize_video_optimized(source, output_path, output_dir)
            
            # Setup exclusion zones before starting processing
            if DRAW_EXCLUSION_ZONES == 'True':   
                logging.info("Setting up exclusion zones...")
                logging.info("🔧 Setting up exclusion zones...")
                exclusion_zones = setup_exclusion_zones(cap, camera_name)
                if exclusion_zones is None:  # User pressed 'q' to quit
                    logging.info("Setup cancelled by user")
                    logging.info("❌ Setup cancelled by user")
                    return
                logging.info(f"✅ Exclusion zones configured: {len(exclusion_zones)} zones")
            else:
                logging.info("🚫 Exclusion zones are disabled")
                logging.info(f"🔍 Loading exclusion zones config for {camera_name}")
                existing_zones = load_exclusion_zones_config(camera_name)
                if existing_zones is not None:
                    logging.info(f"✓ Using existing exclusion zones config for {camera_name} ({len(existing_zones)} zones)")
                    exclusion_zones = existing_zones
                else:
                    exclusion_zones = []
            
            # Initialize first video chunk (may return None if recordings are disabled)
            out, current_video_path, chunk_start_time = initialize_chunked_video_writer(
                source, output_dir, frame_width, frame_height, fps
            )
            
            # Logging for recording status
            if out is None:
                logging.info("🚫 Video recording is disabled. Frames will not be saved.")
            
            try:
                frame_count = 0
                successful_frames = 0
                last_frame = None  # Store last valid frame
                is_rtsp_source = isinstance(source, str) and source.startswith(('rtsp://', 'rtmp://', 'http://'))
                
                # Frame rate control - different logic for live vs recorded
                if is_rtsp_source:
                    # For RTSP streams, process as fast as possible for live feel
                    # frame_interval = 0  # No artificial delay - process as fast as possible
                    frame_interval = 1.0 / 25.0  # 25 FPS for video files
                    logging.info("Live RTSP stream - processing at maximum speed")
                else:
                    # For video files, maintain reasonable speed
                    frame_interval = 1.0 / 25.0  # 25 FPS for video files
                    logging.info("Video file - targeting 25 FPS for natural playback")
                
                last_process_time = time.time()
                last_cleanup_time = time.time()
                video_start_time = time.time()
                chunk_start_time = time.time()  # Initialize chunk timing
                
                logging.info(f"Starting video processing for {camera_name}...")
                print(f"🎥 Starting video processing for {camera_name}...")
                print("📝 Detailed logs are being written to debug.log")
                
                while (hasattr(cap, 'isOpened') and cap.isOpened()) or (hasattr(cap, 'cap') and cap.cap and cap.cap.isOpened()): #cap.cap is for threaded camera
                    # Check if global stop flag is set
                    if stop_all_streams:
                        logging.info(f"Global stop requested. Stopping processing for {camera_name}.")
                        break
                    
                    current_time = time.time()
                    
                    # Consistent frame timing for both live and recorded
                    elapsed = current_time - last_process_time
                    if frame_interval > 0 and elapsed < frame_interval:  # Only for video files
                        # Only sleep if the remaining time is reasonable
                        sleep_time = frame_interval - elapsed
                        if sleep_time > 0 and sleep_time < frame_interval:
                            time.sleep(sleep_time)
                    
                    last_process_time = time.time()
                    ret, frame = cap.read()
                    
                    # Handle frame read failures
                    if not ret or frame is None:
                        if is_rtsp_source:
                            logging.warning("Error reading frame from threaded camera")
                            # if last_frame is not None:
                            #     display_width = 800  # Set desired display width
                            #     display_height = 600  # Set desired display height  
                            #     display_frame = cv2.resize(last_frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
                            #     cv2.imshow("CCTV Face Recognition", display_frame)
                            #     out.write(last_frame)
                            #     if cv2.waitKey(1) & 0xFF == ord('q'):
                            #         break
                            # continue
                        else:
                            logging.info("End of video stream")
                            break
                    
                    # Store the current frame as last valid frame
                    last_frame = frame.copy()
                    
                    frame_count += 1
                    successful_frames += 1
                    current_time = time.time()
                    
                    global last_detection_results, last_detection_boxes, last_detection_confidences, last_face_encodings
                    
                    # Process frame with model at a fixed interval
                    if frame_count % 25 == 0:  # Increased frequency of detection
                        try:
                            # Clear previous caches
                            last_face_encodings = {}
                            
                            # Build a ROI-limited frame so detection only runs inside configured zones
                            detection_frame, (offset_x, offset_y), used_roi = build_roi_frame(frame, exclusion_zones)
                            if (detection_frame is None) or detection_frame.size == 0:
                                detection_frame = frame
                                offset_x, offset_y, used_roi = 0, 0, False
                            
                            # Use simple detection instead of tracking
                            results = model.predict(
                                detection_frame, 
                                conf=0.35,  # Lower confidence threshold for detection
                                iou=0.5,   # Higher IOU for better box fitting
                                imgsz=640,  # Increased image size for better detection
                                max_det=20,  # Increased max detections
                                verbose=False
                            )
                            
                            # Store detection results
                            last_detection_results = results
                            if results[0].boxes is not None:
                                detection_boxes = results[0].boxes.xyxy.cpu().numpy()
                                detection_confidences = results[0].boxes.conf.cpu().numpy()
                                
                                # Map boxes back to original frame coordinates if we used a ROI crop
                                if used_roi:
                                    detection_boxes[:, [0, 2]] += offset_x
                                    detection_boxes[:, [1, 3]] += offset_y
                                
                                # Keep only detections that fall inside the ROI polygons
                                if exclusion_zones:
                                    keep_indices = [
                                        idx for idx, box in enumerate(detection_boxes)
                                        if is_face_in_exclusion_zone(box, exclusion_zones)
                                    ]
                                else:
                                    keep_indices = list(range(len(detection_boxes)))
                                
                                if keep_indices:
                                    last_detection_boxes = detection_boxes[keep_indices]
                                    last_detection_confidences = detection_confidences[keep_indices]
                                else:
                                    last_detection_boxes = None
                                    last_detection_confidences = None
                            else:
                                last_detection_boxes = None
                                last_detection_confidences = None
                        except Exception as e:
                            logging.info(f"Error in model prediction (frame {frame_count}): {e}")
                    
                    # Process detections (either new or from last detection)
                    if last_detection_boxes is not None:
                        try:
                            # Only process faces every 10 frames
                            if frame_count % 25 == 0:
                                last_processed_faces = []  # Clear previous results
                                # Process each detection
                                for i, (box, conf) in enumerate(zip(last_detection_boxes, last_detection_confidences)):
                                    try:
                                        result = process_detection(
                                            frame, box, conf, conn, cursor,
                                            face_ids, face_names, face_encodings, 
                                            face_id_to_name, camera_name, exclusion_zones, 
                                            frame_count, is_live_stream=is_rtsp_source
                                        )
                                        last_processed_faces.append((box, result))  # Store results
                                    except Exception as e:
                                        logging.info(f"Error processing detection: {e}")
                                        continue
                            else:
                                # Reuse previous face processing results
                                for box, result in last_processed_faces:
                                    if result:
                                        # Draw the cached results
                                        x1, y1, x2, y2 = box
                                        name, color = result
                                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                                        cv2.putText(frame, name, (int(x1), int(y1)-10), 
                                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        except Exception as e:
                            logging.info(f"Error in detection processing (frame {frame_count}): {e}")
                    
                    # Draw exclusion zones on every frame (polygons)
                    try:
                        for i, polygon in enumerate(exclusion_zones):
                            if len(polygon) >= 3:  # Need at least 3 points for a polygon
                                pts = np.array(polygon, np.int32)
                                pts = pts.reshape((-1, 1, 2))
                                cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
                                if polygon:
                                    label_pos = polygon[0]
                                    cv2.putText(frame, f"ROI ZONE {i+1}", (label_pos[0], label_pos[1]-10), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    except Exception as e:
                        logging.debug(f"Error drawing exclusion zones: {e}")
                    
                    # Frame info overlay with prominent frame number (on every frame)
                    try:
                        # Prominent frame number in top-left corner
                        frame_color = (255, 255, 0) 
                        frame_text = f"FRAME: {frame_count:05d}"

                        
                        cv2.putText(frame, frame_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, frame_color, 3)  # Bright color, thick
                        cv2.putText(frame, frame_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)    # Black outline
                        
                        # Additional info below frame number
                        info_text = f"Faces: {len(face_ids)} | Camera: {camera_name}"
                        cv2.putText(frame, info_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    except:
                        pass
                    
                    # Display frame
                    # Need to display the frame in the browser using fastapi and websockets
                    try:
                        display_width = 800  # Set desired display width
                        display_height = 600  # Set desired display height
                        display_frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
                        cv2.imshow("CCTV Face Recognition", display_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            logging.info("User requested quit")
                            break
                    except Exception as e:
                        logging.info(f"Error in display: {e}")

                    # Write frame to output
                    if out is not None:
                        try:
                            out.write(frame)
                        except Exception as e:
                            logging.info(f"Error writing frame: {e}")

                    # Check if we need to start a new video chunk (every 60 seconds)
                    if current_time - chunk_start_time > 60.0:
                        # Close current chunk if writer exists
                        if out is not None:
                            out.release()
                            logging.info(f"Completed video chunk: {current_video_path}")
                        
                        # Start new chunk
                        out, current_video_path, _ = initialize_chunked_video_writer(
                            source, output_dir, frame_width, frame_height, fps
                        )
                        chunk_start_time = time.time()  # Reset chunk timing
                    
                    
                    
                    # Draw exclusion zones on frame (polygons)
                    try:
                        for i, polygon in enumerate(exclusion_zones):
                            if len(polygon) >= 3:  # Need at least 3 points for a polygon
                                pts = np.array(polygon, np.int32)
                                pts = pts.reshape((-1, 1, 2))
                                cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
                                if polygon:
                                    label_pos = polygon[0]
                                    cv2.putText(frame, f"ROI ZONE {i+1}", (label_pos[0], label_pos[1]-10), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    except Exception as e:
                        logging.debug(f"Error drawing exclusion zones: {e}")
                    
                    # Frame info overlay with prominent frame number
                    try:
                       
                        
                        # Prominent frame number in top-left corner
                        frame_color = (255, 255, 0) 
                        frame_text = f"FRAME: {frame_count:05d}"
                        
                        cv2.putText(frame, frame_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, frame_color, 3)  # Bright color, thick
                        cv2.putText(frame, frame_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)    # Black outline
                        
                        # Additional info below frame number
                        info_text = f"Faces: {len(face_ids)} | Camera: {camera_name}"
                        cv2.putText(frame, info_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        if exclusion_zones:
                            exclusion_text = f"ROI Zones: {len(exclusion_zones)}"
                            cv2.putText(frame, exclusion_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                        # Connection status for RTSP streams
                        status_y = 120
                        if is_rtsp_source and hasattr(cap, 'connection_retry_count'):
                            if cap.connection_retry_count == 0:
                                status_text = "🟢 Connected"
                                status_color = (0, 255, 0)
                            else:
                                status_text = f"🟡 Retries: {cap.connection_retry_count}"
                                status_color = (0, 255, 255)
                            cv2.putText(frame, status_text, (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
                    except:
                        pass
                    
                    # Write frame to output
                    if out is not None:
                        try:
                            out.write(frame)
                        except Exception as e:
                            logging.info(f"Error writing frame: {e}")
                        
                    if frame_count % 60 == 0:  # Log progress every 60 frames
                        print(f"Processing frame {frame_count}")
                
                logging.info(f"PROCESSING COMPLETE - Camera: {camera_name}")
                logging.info(f"  Total frames processed: {successful_frames}")
                logging.info(f"  Total faces in database: {len(face_ids)}")
                logging.info(f"  Unknown IDs assigned: {unknown_counter - 1}")
                
                print(f"\n🏁 PROCESSING COMPLETE - {camera_name}")
                print(f"📊 Summary:")
                print(f"   • Frames processed: {successful_frames}")
                print(f"   • Total faces in database: {len(face_ids)}")
                print(f"   • Unknown IDs assigned: {unknown_counter - 1}")
                print(f"📝 Detailed logs saved to debug.log")
                
            finally:
                # Close video writer if it exists
                if out is not None:
                    try:
                        out.release()
                    except Exception as e:
                        logging.error(f"Error releasing video writer: {e}")
                
                # Cleanup based on capture type
                if hasattr(cap, 'stop'):
                    cap.stop()  # ThreadedCamera
                else:
                    cap.release()  # Standard VideoCapture
                out.release()
                cv2.destroyAllWindows()
        finally:
            conn.close()
    
    except Exception as e:
        logging.error(f"Video processing failed: {e}")
        raise
    
# Add this function before the startup_event
def initialize_application_environment():
    """
    Initialize the application environment:
    - Create necessary directories
    - Set up database
    - Perform any required initial setup
    """
    try:
        # Create required directories
        directories = [
            "outputs",           # For video output
            "faces",             # For storing face images
            "logs",              # For log files
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            logging.info(f"Created directory: {directory}")
        
        # Initialize database
        os.makedirs('DB', exist_ok=True)
        conn = sqlite3.connect('DB/face_recognition.db')
        cursor = conn.cursor()
        
        # Create faces table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS faces (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            encoding BLOB NOT NULL,
            face_image BLOB NOT NULL,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
        
        # Create counter table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS counter (
            id INTEGER PRIMARY KEY,
            next_person_id INTEGER NOT NULL
        )''')
        
        # Create person_tracking table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS person_tracking (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            person_name TEXT NOT NULL,
            entry_time TIMESTAMP NOT NULL,
            camera_name TEXT NOT NULL,
            entry_photo BLOB,
            FOREIGN KEY (person_id) REFERENCES faces (id)
        )''')
        
        # Initialize counter if it doesn't exist
        cursor.execute('SELECT next_person_id FROM counter WHERE id = 1')
        if not cursor.fetchone():
            cursor.execute('INSERT INTO counter (id, next_person_id) VALUES (1, 1)')
        
        conn.commit()
        conn.close()
        
        logging.info("Application environment initialized successfully")
        return True
    
    except Exception as e:
        logging.error(f"Failed to initialize application environment: {e}")
        return False

# --------------------------------(MAIN BLOCK)--------------------------------
if __name__ == "__main__":
    import sys
    
    # Check if the script is run with a special flag to start FastAPI server
    if "--server" in sys.argv:
        # Register initial employees before starting the server
        run_fastapi_server()
    else:
        # Original video processing logic
        try:
            register_initial_employees()
            # src = "inputs/default.mp4"
            # src = "inputs/nspira/clip_20250630_100059.mp4"
            # src = "inputs/nspira/clip_emp_11.mp4"
            # src = "clip_20250703_161512.mp4"
            # src = "rtsp://admin:Admin@123@103.110.239.201:562/live"   #TexValley
            # src = "rtsp://admin:Admin@123@103.110.239.201:555/live"   #BBB_Entry
            # src = "rtsp://admin:admin@123@192.168.1.135/streaming/channels/101"   #Kato_HR
            # src = "rtsp://admin:admin@123@192.168.1.145:554/cam/realmonitor?channel=1&subtype=0"   #Kato_VA
            # src = "rtsp://root1:root@123@192.168.9.239/axis-media/media.amp"    #nspira_entry
            # src = "track_emp.mp4"
            # src = "rtsp://admin:admin%402025@katomaran.dyndns.org:10071/streaming/channels/101"
            src = os.getenv("RTSP",0)    #nspira_exit
            # src = "recording_rn/Camera_239_201_20250629_121430/recording_20250629_121430.mp4"
            # src = "inputs/records/clip_20250704_090123.mp4"
            # src = "inputs/records/clip_20250704_090323.mp4"
            # src = "inputs/records/clip_20250704_090524.mp4"
            # src = "inputs/records/clip_20250704_090724.mp4"
            # src = "inputs/records/clip_20250704_090924.mp4"
            # src = "inputs/records/clip_20250704_091124.mp4"
            # src = "inputs/records/clip_20250704_091324.mp4"
            # src = "inputs/records/clip_20250704_091524.mp4"
            # src = "inputs/records/clip_20250704_091724.mp4"
            # src = "inputs/records/clip_20250704_091924.mp4"
            # src = "inputs/clip1.mp4"
            # src = "inputs/clip2.mp4"
            # src = "inputs/clip3.mp4"
            # src = "inputs/test_clip.mp4"
            # src = "inputs/clip4.mp4"
            # src = "inputs/clip5.mp4"
            # src = "inputs/clip6.mp4"
            # src = "inputs/clip7.mp4"
            # src = "inputs/clip8.mp4"
            # src = "inputs/clip9.mp4"
            # src = "inputs/clip_entry_test_1_trim.mp4" 
            # src = "inputs/clip_exit_test_1.mp4"
            # src = "inputs/clip_entry_test_2_trim.mp4"
            # src = "last_3_seconds.mp4"
            # src = 0
            # src = "clip.mp4"

            
            # Auto-extract camera name from RTSP URL for accurate identification
            if isinstance(src, str) and src.startswith(('rtsp://', 'rtmp://', 'http://')):
                import urllib.parse
                parsed = urllib.parse.urlparse(src)
                if parsed.hostname:
                    # Extract IP and create meaningful camera name
                    ip_parts = parsed.hostname.split('.')
                    if len(ip_parts) >= 4:
                        camera_name = f"{os.getenv('CAMERA_NAME','Entry_camera')}"  # e.g., Camera_1_135 or Camera_1_145
                    else:
                        camera_name = f"Camera_{parsed.hostname}"
                else:
                    camera_name = "Camera_Unknown"
            else:
                camera_name = "Camera_Local"
            
            output_dir = "outputs"
            os.makedirs(output_dir, exist_ok=True)
            
            logging.info(f"Starting video processing with 1-minute chunks for {camera_name}")
            logging.info(f"Source: {src}")
            logging.info(f"Output directory: {output_dir}")
            
            # Note: output_path is not used anymore as we create timestamped chunks
            process_video(source=src, output_path="", output_dir=output_dir, camera_name=camera_name)
            
        except Exception as e:
            logging.error(f"Main execution failed: {e}")
