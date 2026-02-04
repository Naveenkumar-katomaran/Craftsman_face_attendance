import cv2
import os
import time
import threading
from queue import Queue
import logging


# Threaded video capture class to prevent buffer accumulation
class ThreadedCamera:
    def __init__(self, source):
        self.source = source
        self.is_rtsp = isinstance(source, str) and source.startswith(('rtsp://', 'rtmp://', 'http://'))
        self.cap = None
        self.frame_queue = Queue(maxsize=5)  # Larger buffer for smoother playback
        self.stopped = False
        self.thread = None
        self.last_frame = None
        self.connection_retry_count = 0
        self.max_retry_delay = 30  # Maximum delay between retries (seconds)
        
        # Initialize connection with infinite retry
        self._connect_with_retry()
    
    def _connect_with_retry(self):
        """Establish connection with infinite retry logic"""
        while not self.stopped:
            try:
                if self.cap:
                    self.cap.release()
                    self.cap = None
                
                logging.info(f"Attempting to connect to {self.source} (Attempt #{self.connection_retry_count + 1})")
                
                if self.is_rtsp:
                    # Set RTSP options for minimal latency and timeout
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                        "rtsp_transport;tcp|"
                        "rtsp_flags;prefer_tcp|"
                        "fflags;nobuffer|"
                        "timeout;20000000|"  # 20 second timeout
                        "stimeout;5000000"   # 5 second socket timeout
                    )
                    self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.cap.set(cv2.CAP_PROP_FPS, 15)
                else:
                    self.cap = cv2.VideoCapture(self.source)
                
                # Test if connection is working
                if self.cap and self.cap.isOpened():
                    # Try to read a test frame
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        logging.info(f"✓ Successfully connected to {self.source}")
                        self.connection_retry_count = 0  # Reset counter on success
                        self.last_frame = frame.copy()
                        return  # Success!
                    else:
                        raise Exception("Could not read frame from source")
                else:
                    raise Exception("Could not open video source")
                
            except Exception as e:
                self.connection_retry_count += 1
                # Calculate exponential backoff delay (1, 2, 4, 8, 16, 30, 30, 30...)
                delay = min(2 ** min(self.connection_retry_count - 1, 4), self.max_retry_delay)
                
                logging.warning(f"✗ Connection failed: {e}")
                logging.info(f"Retrying in {delay} seconds... (Attempt #{self.connection_retry_count})")
                
                # Wait before retrying, but check if we should stop
                for _ in range(int(delay * 10)):  # Check every 0.1 seconds
                    if self.stopped:
                        return
                    time.sleep(0.1)
        
    def start(self):
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self
    
    def _update(self):
        consecutive_failures = 0
        while not self.stopped:
            try:
                if not self.cap or not self.cap.isOpened():
                    logging.warning("Connection lost, attempting to reconnect...")
                    self._connect_with_retry()
                    if self.stopped:
                        break
                    consecutive_failures = 0
                    continue
                
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    consecutive_failures += 1
                    logging.info(f"Failed to read frame (consecutive failures: {consecutive_failures})")
                    
                    if self.is_rtsp:
                        # For RTSP streams, try to reconnect after several failures
                        if consecutive_failures >= 5:
                            logging.warning(f"Multiple consecutive failures ({consecutive_failures}), reconnecting...")
                            self._connect_with_retry()
                            consecutive_failures = 0
                            continue
                        else:
                            time.sleep(0.1)  # Brief pause before retry
                            continue
                    else:
                        # For video files, we've reached the end
                        logging.info("ThreadedCamera: End of video file reached")
                        break
                
                # Successfully read frame
                consecutive_failures = 0
                self.last_frame = frame.copy()
                
                # Always keep only the latest frame in queue
                if not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()  # Remove old frame
                    except:
                        pass
                
                try:
                    self.frame_queue.put(frame, block=False)
                except:
                    pass  # Queue full, skip this frame
                    
            except Exception as e:
                consecutive_failures += 1
                logging.info(f"Exception in _update: {e} (consecutive failures: {consecutive_failures})")
                
                if self.is_rtsp and consecutive_failures >= 3:
                    logging.warning("Multiple exceptions, attempting to reconnect...")
                    self._connect_with_retry()
                    consecutive_failures = 0
                else:
                    time.sleep(0.5)  # Wait before retrying
    
    def read(self):
        if not self.frame_queue.empty():
            return True, self.frame_queue.get()
        elif self.last_frame is not None:
            return True, self.last_frame.copy()
        else:
            return False, None
    
    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join()
        self.cap.release()
    
    def isOpened(self):
        return self.cap and self.cap.isOpened() #self.cap is for threaded camera
    
    def get(self, prop):
        return self.cap.get(prop)