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
from database import get_next_person_id
def register_initial_employees():
    """
    Register employees from inputs/employees directory if no faces are in the database
    """
    try:
        # Setup database connection
        os.makedirs('DB', exist_ok=True)
        conn = sqlite3.connect('DB/face_recognition.db')
        cursor = conn.cursor()
        
        # Create tables if they don't exist
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS faces (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            encoding BLOB NOT NULL,
            face_image BLOB NOT NULL,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS counter (
            id INTEGER PRIMARY KEY,
            next_person_id INTEGER NOT NULL
        )''')
        
        # Initialize counter if it doesn't exist
        cursor.execute('SELECT next_person_id FROM counter WHERE id = 1')
        if not cursor.fetchone():
            cursor.execute('INSERT INTO counter (id, next_person_id) VALUES (1, 1)')
        
        conn.commit()
        
        # Check if any faces exist in the database
        cursor.execute('SELECT COUNT(*) FROM faces')
        face_count = cursor.fetchone()[0]
        
        logging.info(f"INITIAL REGISTRATION: Current face count in database: {face_count}")
        
        if face_count == 0:
            logging.info("No faces found in database. Initiating employee registration...")
            
            # Initialize InsightFace
            try:
                insightface_app = insightface.app.FaceAnalysis(name='buffalo_s')
                insightface_app.prepare(ctx_id=-1, det_size=(640, 640))
            except Exception as init_error:
                logging.error(f"Failed to initialize InsightFace: {init_error}")
                conn.close()
                return
            
            # Process employee folder
            employee_folder = 'inputs/employees'
            os.makedirs(employee_folder, exist_ok=True)
            
            # Log folder contents for debugging
            try:
                employee_files = os.listdir(employee_folder)
                logging.info(f"Employee folder contents: {employee_files}")
                if not employee_files:
                    logging.warning("No files found in inputs/employees folder!")
            except Exception as list_error:
                logging.error(f"Error listing employee folder: {list_error}")
            
            # Use the same database connection
            try:
                processed, added, skipped = process_employee_folder(
                    employee_folder, 
                    insightface_app, 
                    conn, 
                    cursor, 
                    interactive=False, 
                    skip_existing=True, 
                    min_confidence=0.3
                )
                
                logging.info(f"Employee Registration Summary:")
                logging.info(f"Images processed: {processed}")
                logging.info(f"Faces added: {added}")
                logging.info(f"Faces skipped: {skipped}")
                
                # Verify database after registration
                cursor.execute('SELECT COUNT(*) FROM faces')
                final_face_count = cursor.fetchone()[0]
                logging.info(f"FINAL DATABASE: Total faces after registration: {final_face_count}")
                
            except Exception as process_error:
                logging.error(f"Error during employee folder processing: {process_error}")
                import traceback
                traceback.print_exc()
            
            conn.close()
        else:
            logging.info(f"Database already contains {face_count} faces. Skipping initial registration.")
            conn.close()
    except Exception as e:
        logging.error(f"Error during initial employee registration: {e}")
        import traceback
        traceback.print_exc()


def process_employee_folder(folder_path, insightface_app, conn, cursor, interactive=True, skip_existing=True, min_confidence=0.3):
    """Process all images in the employee folder"""
    try:
        # Ensure folder_path is a Path object
        folder_path = Path(folder_path)
        
        if not folder_path.exists():
            logging.error(f"Folder does not exist: {folder_path}")
            return 0, 0, 0
        
        # Find all image files
        SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        for ext in SUPPORTED_FORMATS:
            image_files.extend(folder_path.glob(f"*{ext}"))
            image_files.extend(folder_path.glob(f"*{ext.upper()}"))
        
        logging.info(f"EMPLOYEE REGISTRATION: Found {len(image_files)} image files to process")
        
        if not image_files:
            logging.warning(f"No image files found in {folder_path}")
            return 0, 0, 0
        
        total_processed = 0
        total_faces_added = 0
        total_faces_skipped = 0
        
        for image_file in image_files:
            try:
                logging.info(f"\n📸 Processing: {image_file.name}")
                
                # Load image
                image = load_and_preprocess_image(str(image_file))
                if image is None:
                    logging.warning(f"❌ Could not load {image_file.name}")
                    continue
                
                # Detect faces with specified threshold
                faces = detect_faces_in_image(insightface_app, image, min_confidence=min_confidence)
                logging.info(f"FACE DETECTION: Found {len(faces)} faces in {image_file.name}")
                
                if not faces:
                    logging.warning(f"❌ No faces detected in {image_file.name}")
                    continue
                
                # Extract suggested name from filename
                suggested_name = extract_name_from_filename(image_file)
                logging.info(f"SUGGESTED NAME: {suggested_name}")
                
                for i, face_data in enumerate(faces):
                    face_num = i + 1
                    
                    # Check if face already exists
                    existing_id, existing_name, similarity = check_face_exists(
                        cursor, face_data['embedding']
                    )
                    
                    if existing_id and skip_existing:
                        logging.info(f"⏭️  Face {face_num} already exists as '{existing_name}' (similarity: {similarity:.3f})")
                        total_faces_skipped += 1
                        continue
                    
                    # Determine name for this face
                    if len(faces) == 1:
                        # Single face - use filename-based name
                        default_name = suggested_name or f"employee_{get_next_person_id(cursor)}"
                    else:
                        # Multiple faces - add face number
                        base_name = suggested_name or image_file.stem
                        default_name = f"{base_name}_face_{face_num}"
                    
                    # Non-interactive mode
                    name = default_name
                    
                    logging.info(f"PROCESSING FACE: Name = {name}")
                    
                    # Add face to database
                    face_id = add_face_to_database(
                        conn, cursor, name, face_data['embedding'], face_data['face_image']
                    )
                    
                    if face_id:
                        total_faces_added += 1
                        logging.info(f"✅ Added face to database: {name} (ID: {face_id})")
                        
                        # Save face image to faces folder
                        faces_dir = Path("faces")
                        faces_dir.mkdir(exist_ok=True)
                        face_image_path = faces_dir / f"{name}.jpg"
                        cv2.imwrite(str(face_image_path), face_data['face_image'])
                    else:
                        logging.error(f"❌ Failed to add face {face_num}")
                
                total_processed += 1
            
            except Exception as image_error:
                logging.error(f"Error processing image {image_file.name}: {image_error}")
                import traceback
                traceback.print_exc()
        
        logging.info(f"EMPLOYEE REGISTRATION SUMMARY:")
        logging.info(f"Total images processed: {total_processed}")
        logging.info(f"Total faces added: {total_faces_added}")
        logging.info(f"Total faces skipped: {total_faces_skipped}")
        
        return total_processed, total_faces_added, total_faces_skipped
    
    except Exception as folder_error:
        logging.error(f"Critical error in employee folder processing: {folder_error}")
        import traceback
        traceback.print_exc()
        return 0, 0, 0

def load_and_preprocess_image(image_path):
    """Load and preprocess image for face detection"""
    try:
        # Try to load with OpenCV first
        image = cv2.imread(image_path)
        if image is None:
            # If OpenCV fails, try with PIL
            pil_image = Image.open(image_path).convert('RGB')
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        if image is None:
            raise ValueError("Could not load image")
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Resize if image is too large (for processing efficiency)
        max_size = 1024
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            logging.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")
        
        return image
    except Exception as e:
        logging.error(f"Error loading image {image_path}: {e}")
        return None

def detect_faces_in_image(insightface_app, image, min_confidence=0.3):
    """Detect faces in image and return face data"""
    try:
        faces = insightface_app.get(image)
        
        if not faces:
            # Try with different detection sizes if no faces found
            logging.info("No faces detected with default settings, trying alternative detection...")
            app_alt = insightface.app.FaceAnalysis(name='buffalo_s')
            app_alt.prepare(ctx_id=-1, det_size=(320, 320))  # Smaller detection size
            faces = app_alt.get(image)
            
            if not faces:
                # Try with even smaller detection size
                app_alt2 = insightface.app.FaceAnalysis(name='buffalo_s')
                app_alt2.prepare(ctx_id=-1, det_size=(160, 160))
                faces = app_alt2.get(image)
        
        if not faces:
            return []
        
        face_data = []
        for i, face in enumerate(faces):
            if face.det_score < min_confidence:  # Much lower threshold
                logging.info(f"Low confidence face {i} detected: {face.det_score:.3f} (including anyway)")
                # Don't skip - include low confidence faces too
            
            # Extract face bounding box
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            
            # Extract face region with padding
            h, w = image.shape[:2]
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            
            face_image = image[y1:y2, x1:x2]
            
            # Resize face image to standard size
            face_image = cv2.resize(face_image, (160, 160))
            
            face_data.append({
                'embedding': face.embedding,
                'face_image': face_image,
                'confidence': face.det_score,
                'bbox': (x1, y1, x2, y2)
            })
        
        return face_data
    except Exception as e:
        logging.error(f"Error detecting faces: {e}")
        return []

# Copy the process_employee_folder function from register_employees.py

def extract_name_from_filename(filepath):
    """Extract person name from filename"""
    filename = Path(filepath).stem
    # Remove common suffixes and clean up
    name = filename.replace('_', ' ').replace('-', ' ')
    # Remove numbers and common photo suffixes
    name = ' '.join(word for word in name.split() if not word.isdigit() and word.lower() not in ['photo', 'pic', 'image', 'face'])
    return name.strip().title() if name.strip() else None

def check_face_exists(cursor, new_embedding, similarity_threshold=0.8):
    """Check if face already exists in database"""
    try:
        cursor.execute('SELECT id, name, encoding FROM faces')
        results = cursor.fetchall()
        
        for face_id, name, encoding_blob in results:
            try:
                existing_embedding = pickle.loads(encoding_blob)
                similarity = np.dot(new_embedding, existing_embedding) / (
                    np.linalg.norm(new_embedding) * np.linalg.norm(existing_embedding)
                )
                
                if similarity > similarity_threshold:
                    return face_id, name, similarity
            except:
                continue
        
        return None, None, 0.0
    except Exception as e:
        logging.error(f"Error checking face existence: {e}")
        return None, None, 0.0

def add_face_to_database(conn, cursor, name, embedding, face_image):
    """Add face to database"""
    try:
        face_id = str(uuid.uuid4())
        
        # Convert face image to blob
        is_success, buffer = cv2.imencode(".jpg", face_image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not is_success:
            raise ValueError("Failed to encode face image")
        
        face_image_blob = buffer.tobytes()
        encoding_blob = pickle.dumps(embedding)
        
        cursor.execute('''
        INSERT INTO faces (id, name, encoding, face_image) 
        VALUES (?, ?, ?, ?)
        ''', (face_id, name, encoding_blob, face_image_blob))
        
        conn.commit()
        logging.info(f"✅ Added {name} to database (ID: {face_id[:8]}...)")
        return face_id
    except Exception as e:
        logging.error(f"Error adding face to database: {e}")
        return None