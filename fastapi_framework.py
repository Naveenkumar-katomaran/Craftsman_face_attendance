
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, Form
from fastapi.responses import JSONResponse
import uvicorn
import os
import logging
import datetime
from initial_registration import register_initial_employees
from initial_registration import check_face_exists,add_face_to_database
import sqlite3
import cv2
import numpy as np
import insightface
from pathlib import Path
import json
import requests
from dotenv import load_dotenv

load_dotenv()

# Create FastAPI app
app = FastAPI(title="Face Recognition Inference Server")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Add a simple health check endpoint
@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {"status": "healthy"}

def run_fastapi_server(host="0.0.0.0", port=8000):
    """
    Run the FastAPI server
    
    Parameters:
    - host: Host to bind the server (default: 0.0.0.0)
    - port: Port to run the server (default: 8000)
    """
    uvicorn.run(
        "main:app", 
        host=host, 
        port=port, 
        reload=False,
        workers=1
    )
    

# Modify startup_event to call initialize_application_environment
@app.on_event("startup")
async def startup_event():
    from gpu_engine import initialize_application_environment,process_video
    try:
        # # Run employee registration in a separate thread to avoid blocking startup
        # import threading
        # registration_thread = threading.Thread(target=register_initial_employees, daemon=True)
        # registration_thread.start()
        # logging.info("Employee registration thread started during server startup")
        register_initial_employees()
    except Exception as e:
        logging.error(f"Failed to start employee registration thread: {e}")

    try:
        # Initialize application environment
        if not initialize_application_environment():
            logging.error("Failed to initialize application environment")
        
        # Hardcoded RTSP stream processing
        def process_stream():
            try:
                # Initialize video processing with the stream source
                process_video(
                    source=os.getenv("RTSP"), 
                    output_path="", 
                    output_dir="outputs", 
                    camera_name=os.getenv("CAMERA_NAME","Entry_camera")
                )
            except Exception as stream_error:
                logging.error(f"Live stream processing error: {stream_error}")
        
        # Start processing in a separate thread
        import threading
        processing_thread = threading.Thread(target=process_stream)
        processing_thread.start()
    
    except Exception as e:
        logging.error(f"Failed during server startup: {e}")

    # Add to background tasks
        if background_tasks is None:
            background_tasks = BackgroundTasks()
    try:
        def process_stream():
            try:
                # Initialize video processing with the stream source
                process_video(
                    source=os.getenv("RTSP"), 
                    output_path="", 
                    output_dir="outputs", 
                    camera_name=os.getenv("CAMERA_NAME","Entry_camera")
                )
            except Exception as stream_error:
                logging.error(f"Live stream processing error: {stream_error}")
        
        
        
        background_tasks.add_task(process_stream)
        
        return JSONResponse(
            status_code=202,
            content={
                "message": "Stream processing started",
                "camera_name": os.getenv("CAMERA_NAME","Entry_camera"),
                "source": os.getenv("RTSP")
            }
        )
    
    except Exception as e:
        logging.error(f"Live stream endpoint error: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error during stream setup"}
        )
      
             
@app.post("/register_employee")
async def register_employee(
    name: str = Form(...),
    image: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Endpoint to register a new employee with image and name
    
    Expects:
    - name: Employee name (form-data)
    - image: Image file (jpg, png, etc.)
    """
    try:
        # Validate input
        if not name:
            return JSONResponse(
                status_code=400, 
                content={"error": "Name is required"}
            )
        
        if not image.filename:
            return JSONResponse(
                status_code=400, 
                content={"error": "Image file is required"}
            )
        
        # Validate file type
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        file_ext = Path(image.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            return JSONResponse(
                status_code=400, 
                content={
                    "error": f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}"
                }
            )
        
        # Background task for employee registration
        def process_employee_registration():
            try:
                # Read image file
                image_content = image.file.read()
                
                # Convert to numpy array
                nparr = np.frombuffer(image_content, np.uint8)
                image_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if image_np is None:
                    logging.error(f"Failed to decode image for {name}")
                    return
                
                # Prepare InsightFace for face detection
                faces = insightface_app.get(image_np)
                
                if not faces:
                    logging.warning(f"No faces detected in image for {name}")
                    return
                
                # Process each detected face
                for face in faces:
                    # Extract face region
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = bbox
                    
                    # Pad face region
                    h, w = image_np.shape[:2]
                    padding = 20
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(w, x2 + padding)
                    y2 = min(h, y2 + padding)
                    
                    face_image = image_np[y1:y2, x1:x2]
                    
                    # Resize face image
                    face_image = cv2.resize(face_image, (160, 160))
                    
                    # Prepare database connection
                    os.makedirs('DB', exist_ok=True)
                    conn = sqlite3.connect('DB/face_recognition.db')
                    cursor = conn.cursor()
                    
                    try:
                        # Check if face already exists
                        existing_id, existing_name, similarity = check_face_exists(
                            cursor, face.embedding
                        )
                        
                        if existing_id:
                            logging.warning(f"Face similar to {name} already exists: {existing_name}")
                            return
                        
                        # Add face to database
                        face_id = add_face_to_database(
                            conn, cursor, name, face.embedding, face_image
                        )
                        
                        if face_id:
                            # Save face image to faces directory
                            faces_dir = Path("faces")
                            faces_dir.mkdir(exist_ok=True)
                            
                            # Create unique filename to prevent overwriting
                            safe_name = "".join(
                                c for c in name if c.isalnum() or c in (' ', '_')
                            ).rstrip()
                            safe_name = safe_name.replace(' ', '_')
                            
                            # Add timestamp to filename to ensure uniqueness
                            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            face_image_path = faces_dir / f"{safe_name}_{timestamp}.jpg"
                            
                            cv2.imwrite(str(face_image_path), face_image)
                            
                            logging.info(f"Successfully registered employee: {name}")
                        
                    except Exception as db_error:
                        logging.error(f"Database registration error: {db_error}")
                    finally:
                        conn.close()
            
            except Exception as e:
                logging.error(f"Employee registration error: {e}")
        
        # Add to background tasks
        if background_tasks is None:
            background_tasks = BackgroundTasks()
        
        background_tasks.add_task(process_employee_registration)
        
        return JSONResponse(
            status_code=202,
            content={
                "message": "Employee registration started",
                "name": name,
                "filename": image.filename
            }
        )
    
    except Exception as e:
        logging.error(f"Endpoint error: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"}
        )

