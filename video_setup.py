import cv2
import os
import datetime
import time
import logging
from threaded_camera import ThreadedCamera
from dotenv import load_dotenv

load_dotenv()
STORE_RECORDINGS = os.getenv('STORE_RECORDINGS', 'False')
def initialize_video_optimized(source, output_path, output_dir):
    try:
        if not os.access(output_dir, os.W_OK):
            raise IOError(f"No write permission for output directory: {output_dir}")
        
        # For video files, use simple OpenCV VideoCapture, for RTSP use ThreadedCamera
        is_rtsp_source = isinstance(source, str) and source.startswith(('rtsp://', 'rtmp://', 'http://'))
        
        if is_rtsp_source:
            # Use threaded camera for RTSP streams to prevent buffer accumulation
            logging.info("Initializing RTSP connection with infinite retry capability...")
            cap = ThreadedCamera(source).start()
            
            # Wait for successful connection (ThreadedCamera handles retries internally)
            while cap.last_frame is None:
                if cap.stopped:
                    raise IOError("Camera setup was stopped")
                time.sleep(0.1)
            
            logging.info("RTSP connection established successfully!")
        else:
            # Use simple VideoCapture for video files
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise IOError(f"Failed to open video file: {source}")
        
        # Get actual video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = max(1, min(int(cap.get(cv2.CAP_PROP_FPS)), 30))  # Cap FPS at 30
        
        # For RTSP, use dimensions from the first frame if properties are not available
        if is_rtsp_source and cap.last_frame is not None:
            if frame_width <= 0 or frame_height <= 0:
                frame_height, frame_width = cap.last_frame.shape[:2]
                logging.info(f"Using frame dimensions from first frame: {frame_width}x{frame_height}")
        
        # Set reasonable defaults if properties are still not available
        if frame_width <= 0:
            frame_width = 640
        if frame_height <= 0:
            frame_height = 480
        if fps <= 0:
            fps = 25
        
        logging.info(f"Video properties: {frame_width}x{frame_height} @ {fps}fps")
        return cap, frame_width, frame_height, fps
        
    except Exception as e:
        logging.error(f"Video initialization failed: {e}")
        raise
    
def initialize_chunked_video_writer(source, output_dir, frame_width, frame_height, fps):
    """Initialize video writer for 1-minute chunks with timestamp naming"""
    try:
        # Check if recordings should be stored using global configuration
        
        if not STORE_RECORDINGS.lower() in ('true', '1', 'yes'):
            print("🚫 Video recording is disabled by STORE_RECORDINGS configuration")
            return None, None, None
        
        # Existing code remains the same
        if not os.access(output_dir, os.W_OK):
            raise IOError(f"No write permission for output directory: {output_dir}")
        
        # Generate unique filename
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"video_{timestamp}.mp4")
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path, 
            fourcc, 
            fps, 
            (frame_width, frame_height)
        )
        
        return out, output_path, timestamp
        
    except Exception as e:
        logging.error(f"Video chunk initialization failed: {e}")
        return None, None, None