import os
import sqlite3
import pickle
import logging
import numpy as np
import cv2
import datetime
import pytz
import requests
import json
from dotenv import load_dotenv

# ------------------------
# Load environment variables
# ------------------------
load_dotenv()
API_ENDPOINT = os.getenv("API_ENDPOINT", "https://kato-bms-api.surveillant.tech/api/v1/attendences")
CAMERA_ID = os.getenv("CAMERA_ID", "83dde245-5df6-4211-aa4d-cef91be9e9d11")
ATTENDANCE_TYPE = os.getenv("ATTENDANCE_TYPE", "IN")
API_KEY = os.getenv("API_KEY", "fe1558bc8037fecae995db31718f6661")

# ------------------------
# Logging
# ------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ------------------------
# Database Setup
# ------------------------
def setup_database():
    try:
        os.makedirs('DB', exist_ok=True)
        conn = sqlite3.connect('DB/face_recognition.db')
        cursor = conn.cursor()

        # Faces table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS faces (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            encoding BLOB NOT NULL,
            face_image BLOB NOT NULL,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')

        # Counter table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS counter (
            id INTEGER PRIMARY KEY,
            next_person_id INTEGER NOT NULL
        )
        ''')

        # Person tracking table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS person_tracking (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            person_name TEXT NOT NULL,
            entry_time TIMESTAMP NOT NULL,
            camera_name TEXT NOT NULL,
            entry_photo BLOB,
            FOREIGN KEY (person_id) REFERENCES faces (id)
        )
        ''')

        # Initialize counter if not exists
        cursor.execute('SELECT next_person_id FROM counter WHERE id = 1')
        if not cursor.fetchone():
            cursor.execute('INSERT INTO counter (id, next_person_id) VALUES (1, 1)')
        conn.commit()

        logging.info("Database initialized successfully")
        return conn, cursor
    except sqlite3.Error as e:
        logging.error(f"Database setup failed: {e}")
        raise

# ------------------------
# Get next person ID
# ------------------------
def get_next_person_id(cursor, conn):
    try:
        cursor.execute('SELECT next_person_id FROM counter WHERE id = 1')
        result = cursor.fetchone()
        if not result:
            raise ValueError("Counter table is empty")
        next_id = result[0]
        cursor.execute('UPDATE counter SET next_person_id = ? WHERE id = 1', (next_id + 1,))
        conn.commit()
        return next_id
    except sqlite3.Error as e:
        logging.error(f"Failed to get next person ID: {e}")
        raise

# ------------------------
# Create faces directory
# ------------------------
def create_faces_directory():
    try:
        if not os.path.exists("faces"):
            os.makedirs("faces")
            logging.info("Created faces directory")
    except OSError as e:
        logging.error(f"Failed to create faces directory: {e}")
        raise

# ------------------------
# Load all face data
# ------------------------
def get_all_face_data(cursor, similarity_threshold=0.8):
    try:
        cursor.execute('SELECT id, name, encoding FROM faces')
        results = cursor.fetchall()
        face_ids, face_names, face_encodings = [], [], []
        for face_id, name, encoding_blob in results:
            try:
                encoding = pickle.loads(encoding_blob)
                face_ids.append(face_id)
                face_names.append(name)
                face_encodings.append(encoding)
            except pickle.UnpicklingError:
                logging.warning(f"Error unpickling encoding for face ID: {face_id}")

        logging.info(f"Loaded {len(face_ids)} faces from database")
        detect_existing_duplicates(face_ids, face_names, face_encodings, similarity_threshold)
        return face_ids, face_names, face_encodings
    except sqlite3.Error as e:
        logging.error(f"Failed to load face data: {e}")
        return [], [], []

# ------------------------
# Detect duplicates in DB
# ------------------------
def detect_existing_duplicates(face_ids, face_names, face_encodings, similarity_threshold=0.8):
    duplicates_found = []
    for i in range(len(face_encodings)):
        for j in range(i + 1, len(face_encodings)):
            try:
                similarity = np.dot(face_encodings[i], face_encodings[j]) / (
                    np.linalg.norm(face_encodings[i]) * np.linalg.norm(face_encodings[j])
                )
                if similarity > similarity_threshold:
                    duplicate_pair = {
                        'name1': face_names[i],
                        'name2': face_names[j],
                        'id1': face_ids[i],
                        'id2': face_ids[j],
                        'similarity': similarity
                    }
                    duplicates_found.append(duplicate_pair)
                    logging.warning(f"EXISTING DUPLICATE: {face_names[i]} and {face_names[j]} similarity {similarity:.3f}")
            except Exception as e:
                logging.info(f"Error comparing faces {i} and {j}: {e}")

    if duplicates_found:
        logging.warning(f"Found {len(duplicates_found)} duplicate pairs in database")
    else:
        logging.info("No duplicates detected in existing database")

# ------------------------
# Update last seen
# ------------------------
def update_face_last_seen(conn, cursor, face_id):
    try:
        cursor.execute('UPDATE faces SET last_seen = CURRENT_TIMESTAMP WHERE id = ?', (face_id,))
        conn.commit()
    except sqlite3.Error as e:
        logging.error(f"Failed to update last seen for face ID {face_id}: {e}")

# ------------------------
# Create person entry record
# ------------------------
def create_person_entry_record(conn, cursor, person_id, person_name, camera_name, face_image):

    print(f"DEBUG: person_name = '{person_name}'")

    try:
        # Timestamp in IST
        entry_time = datetime.datetime.now(datetime.timezone.utc).astimezone(pytz.timezone('Asia/Kolkata'))
        entry_time_str = entry_time.isoformat()

        # Encode face image
        face_bytes = None
        if face_image is not None:
            is_success, buffer = cv2.imencode(".jpg", face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if is_success:
                face_bytes = buffer.tobytes()

        # Insert into DB
        cursor.execute('''
        INSERT INTO person_tracking (person_id, person_name, entry_time, camera_name, entry_photo)
        VALUES (?, ?, ?, ?, ?)
        ''', (person_id, person_name, entry_time_str, camera_name, face_bytes))
        record_id = cursor.lastrowid
        conn.commit()

        logging.info(f"Created entry record for {person_name} (Person ID: {person_id}, Camera: {camera_name})")

        # Post to API
        post_tracking_data(person_id, person_name, entry_time_str, camera_name, face_bytes)

        return record_id

    except sqlite3.Error as e:
        logging.error(f"Failed to create person entry record: {e}")
        return None

# ------------------------
# Post tracking data to API
# ------------------------
def post_tracking_data(person_id, person_name, entry_time, camera_name, face_image=None):
    try:
        data = {
            "person_id": str(person_id).strip(),
            "name": str(person_name).strip(),
            "entry_time": entry_time,
            "camera_id": CAMERA_ID,
            "attendance_type": ATTENDANCE_TYPE
        }

        files = {}
        if face_image is not None:
            if isinstance(face_image, np.ndarray):
                success, buffer = cv2.imencode(".jpg", face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if success:
                    files['entry_photo_file'] = ('image.jpg', buffer.tobytes(), 'image/jpeg')

        headers = {"Authorization": f"API_KEY {API_KEY}"}

        logging.info("=== DEBUG: Attendance Data ===")
        logging.info(json.dumps(data, indent=2))
        logging.info(f"Files: {list(files.keys())}")


        logging.info(f"Posting attendance data for {person_name} to API...")
        response = requests.post(API_ENDPOINT, data=data, files=files, headers=headers, timeout=10)

        try:
            response_json = response.json()
            logging.info(f"API Response: {json.dumps(response_json, indent=2)}")
        except Exception:
            logging.info(f"API Response Text: {response.text}")

    except Exception as e:
        logging.error(f"Failed to post tracking data: {e}")
