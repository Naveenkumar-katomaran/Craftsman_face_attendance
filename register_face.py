import os
import sqlite3
import logging
import pickle
import uuid
import cv2
from PIL import Image
import numpy as np
import insightface
from pathlib import Path
from database import get_next_person_id, setup_database, create_faces_directory

# ------------------------
# Logging
# ------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ------------------------
# Main Registration Function
# ------------------------
def register_initial_employees(employee_folder='inputs/employees', min_confidence=0.3, skip_existing=True):
    """
    Register employees from a folder if no faces are in the database.
    """
    try:
        # Ensure database and faces directory exist
        conn, cursor = setup_database()
        create_faces_directory()
        os.makedirs(employee_folder, exist_ok=True)

        # Check if database already has faces
        cursor.execute('SELECT COUNT(*) FROM faces')
        face_count = cursor.fetchone()[0]
        logging.info(f"Current face count in database: {face_count}")

        if face_count > 0:
            logging.info("Database already has faces. Skipping registration.")
            conn.close()
            return

        # Initialize InsightFace
        logging.info("Initializing InsightFace (buffalo_s)...")
        app = insightface.app.FaceAnalysis(name='buffalo_s')
        app.prepare(ctx_id=-1, det_size=(640, 640))

        # Get all image files
        SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        for ext in SUPPORTED_FORMATS:
            image_files.extend(Path(employee_folder).glob(f"*{ext}"))
            image_files.extend(Path(employee_folder).glob(f"*{ext.upper()}"))

        logging.info(f"Found {len(image_files)} images in {employee_folder}")
        if not image_files:
            logging.warning("No images found. Exiting registration.")
            conn.close()
            return

        total_processed, total_added, total_skipped = 0, 0, 0

        for image_path in image_files:
            try:
                logging.info(f"\nProcessing image: {image_path.name}")
                image = load_image(image_path)
                if image is None:
                    logging.warning(f"Failed to load {image_path.name}")
                    continue

                faces = detect_faces(app, image, min_confidence=min_confidence)
                logging.info(f"Detected {len(faces)} faces in {image_path.name}")
                if not faces:
                    continue

                suggested_name = extract_name_from_filename(image_path)

                for i, face in enumerate(faces):
                    face_num = i + 1
                    existing_id, existing_name, similarity = check_face_exists(cursor, face['embedding'])
                    if existing_id and skip_existing:
                        logging.info(f"Skipped existing face {existing_name} (similarity: {similarity:.3f})")
                        total_skipped += 1
                        continue

                    # Determine name
                    if len(faces) == 1:
                        default_name = suggested_name or f"employee_{get_next_person_id(cursor)}"
                    else:
                        base_name = suggested_name or image_path.stem
                        default_name = f"{base_name}_face_{face_num}"

                    face_id = add_face_to_database(conn, cursor, default_name, face['embedding'], face['face_image'])
                    if face_id:
                        total_added += 1
                        face_image_path = Path("faces") / f"{default_name}.jpg"
                        cv2.imwrite(str(face_image_path), face['face_image'])

                total_processed += 1

            except Exception as e:
                logging.error(f"Error processing {image_path.name}: {e}")
        
        logging.info(f"\nRegistration Summary:\nImages processed: {total_processed}\nFaces added: {total_added}\nFaces skipped: {total_skipped}")
        conn.close()

    except Exception as e:
        logging.error(f"Critical error during registration: {e}")

# ------------------------
# Helper Functions
# ------------------------
def load_image(image_path):
    """Load and preprocess image for face detection"""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            pil_image = Image.open(str(image_path)).convert('RGB')
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        # Resize large images for efficiency
        h, w = image.shape[:2]
        max_size = 1024
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            image = cv2.resize(image, (int(w*scale), int(h*scale)))
        return image
    except Exception as e:
        logging.error(f"Error loading image {image_path}: {e}")
        return None

def detect_faces(app, image, min_confidence=0.3):
    """Detect faces using InsightFace and return embeddings + face images"""
    faces = app.get(image)
    face_data = []
    for face in faces:
        if face.det_score < min_confidence:
            continue
        x1, y1, x2, y2 = face.bbox.astype(int)
        padding = 20
        h, w = image.shape[:2]
        x1, y1 = max(0, x1-padding), max(0, y1-padding)
        x2, y2 = min(w, x2+padding), min(h, y2+padding)
        face_img = cv2.resize(image[y1:y2, x1:x2], (160, 160))
        face_data.append({'embedding': face.embedding, 'face_image': face_img, 'confidence': face.det_score})
    return face_data

def extract_name_from_filename(filepath):
    """Extract name from filename"""
    name = Path(filepath).stem.replace('_',' ').replace('-',' ')
    name = ' '.join(word for word in name.split() if not word.isdigit() and word.lower() not in ['photo','pic','image','face'])
    return name.strip().title() if name.strip() else None

def check_face_exists(cursor, new_embedding, similarity_threshold=0.8):
    """Check for duplicate faces in the database"""
    cursor.execute('SELECT id, name, encoding FROM faces')
    for face_id, name, encoding_blob in cursor.fetchall():
        try:
            existing_emb = pickle.loads(encoding_blob)
            similarity = np.dot(new_embedding, existing_emb) / (np.linalg.norm(new_embedding) * np.linalg.norm(existing_emb))
            if similarity > similarity_threshold:
                return face_id, name, similarity
        except:
            continue
    return None, None, 0.0

def add_face_to_database(conn, cursor, name, embedding, face_image):
    """Add a new face to database"""
    try:
        face_id = str(uuid.uuid4())
        _, buffer = cv2.imencode('.jpg', face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        cursor.execute('INSERT INTO faces (id, name, encoding, face_image) VALUES (?, ?, ?, ?)',
                       (face_id, name, pickle.dumps(embedding), buffer.tobytes()))
        conn.commit()
        logging.info(f"Added {name} to database (ID: {face_id[:8]}...)")
        return face_id
    except Exception as e:
        logging.error(f"Error adding face {name}: {e}")
        return None

# ------------------------
# Entry Point
# ------------------------
if __name__ == "__main__":
    register_initial_employees()
