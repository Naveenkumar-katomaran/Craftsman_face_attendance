import os
import cv2
import numpy as np
import logging 
def get_mediapipe_landmarks(image, bbox):
    """
    Extract MediaPipe face landmarks from a face crop
    Returns normalized landmarks and the processed image
    """
    from gpu_engine import face_mesh
    try:
        x1, y1, x2, y2 = map(int, bbox)
        h, w = image.shape[:2]
        
        # Ensure bbox is within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            logging.info(f"MEDIAPIPE_DEBUG: Invalid bbox after bounds check: ({x1}, {y1}, {x2}, {y2})")
            return None, None
        
        # Extract face region
        face_crop = image[y1:y2, x1:x2]
        if face_crop.size == 0:
            logging.info(f"MEDIAPIPE_DEBUG: Empty face crop")
            return None, None
        
        crop_h, crop_w = face_crop.shape[:2]
        logging.info(f"MEDIAPIPE_DEBUG: Processing face crop {crop_w}x{crop_h}")
        
        # Convert BGR to RGB for MediaPipe
        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        if face_mesh is None:
            logging.error(f"MEDIAPIPE_DEBUG: face_mesh object is None!")
            return None, None
        
        results = face_mesh.process(rgb_face)
        logging.info(f"MEDIAPIPE_DEBUG: MediaPipe processing completed, results type: {type(results)}")
        
        if results.multi_face_landmarks:
            # Get the first detected face landmarks
            landmarks = results.multi_face_landmarks[0]
            
            # Convert normalized landmarks to pixel coordinates relative to original image
            face_landmarks = []
            for landmark in landmarks.landmark:
                # Convert normalized coordinates to face crop coordinates
                x = int(landmark.x * face_crop.shape[1])
                y = int(landmark.y * face_crop.shape[0])
                
                # Convert to original image coordinates
                orig_x = x1 + x
                orig_y = y1 + y
                
                face_landmarks.append([orig_x, orig_y])
            
            logging.info(f"MEDIAPIPE_DEBUG: Successfully extracted {len(face_landmarks)} landmarks")
            return np.array(face_landmarks), face_crop
        else:
            logging.info(f"MEDIAPIPE_DEBUG: No face landmarks detected by MediaPipe in {crop_w}x{crop_h} crop")
            return None, None
        
    except Exception as e:
        logging.info(f"MEDIAPIPE_DEBUG: Exception extracting landmarks: {e}")
        return None, None
    
def draw_face_landmarks(image, landmarks, color=(0, 255, 0), thickness=1):
    """
    Draw face landmarks on the image
    """
    try:
        if landmarks is None or len(landmarks) == 0:
            return image
        
        # Draw all landmark points
        for landmark in landmarks:
            x, y = int(landmark[0]), int(landmark[1])
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                cv2.circle(image, (x, y), thickness, color, -1)
        
        # Draw specific facial features with different colors
        # Eyes (landmarks 33-133 for right eye, 362-263 for left eye)
        eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                        362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
        
        for idx in eye_landmarks:
            if idx < len(landmarks):
                x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
                if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                    cv2.circle(image, (x, y), 2, (255, 0, 0), -1)  # Blue for eyes
        
        # Nose (landmarks around nose tip and bridge)
        nose_landmarks = [1, 2, 5, 4, 6, 19, 20, 94, 125, 141, 235, 236, 3, 51, 48, 115, 131, 134, 102, 49, 220, 305, 281, 360, 344, 278, 294, 455]
        
        for idx in nose_landmarks:
            if idx < len(landmarks):
                x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
                if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                    cv2.circle(image, (x, y), 2, (0, 255, 255), -1)  # Yellow for nose
        
        # Mouth (landmarks around lips)
        mouth_landmarks = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 
                          13, 82, 81, 80, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
        
        for idx in mouth_landmarks:
            if idx < len(landmarks):
                x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
                if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                    cv2.circle(image, (x, y), 2, (0, 0, 255), -1)  # Red for mouth
        
        return image
        
    except Exception as e:
        logging.info(f"Error drawing face landmarks: {e}")
        return image


def analyze_face_pose_from_mediapipe(landmarks):
    """
    Analyze face pose using MediaPipe landmarks
    Returns (is_valid, reason, pose_info)
    """
    try:
        if landmarks is None or len(landmarks) < 468:
            return False, "Insufficient landmarks detected", None
        
        # Key landmark indices for pose estimation
        nose_tip = landmarks[1]  # Nose tip
        left_eye_inner = landmarks[133]  # Left eye inner corner
        right_eye_inner = landmarks[362]  # Right eye inner corner
        left_mouth = landmarks[61]  # Left mouth corner
        right_mouth = landmarks[291]  # Right mouth corner
        chin = landmarks[175]  # Chin point
        
        # Calculate face center
        face_center_x = (left_eye_inner[0] + right_eye_inner[0]) / 2
        face_center_y = (left_eye_inner[1] + right_eye_inner[1]) / 2
        
        # Calculate eye distance for reference
        eye_distance = np.linalg.norm(np.array(left_eye_inner) - np.array(right_eye_inner))
        
        # Calculate mouth center
        mouth_center_x = (left_mouth[0] + right_mouth[0]) / 2
        mouth_center_y = (left_mouth[1] + right_mouth[1]) / 2
        
        # Estimate yaw (left-right rotation)
        nose_offset_x = nose_tip[0] - face_center_x
        yaw_ratio = nose_offset_x / (eye_distance / 2) if eye_distance > 0 else 0
        yaw_angle = yaw_ratio * 30  # Approximate conversion to degrees
        
        # Estimate pitch (up-down rotation)
        nose_to_mouth_y = mouth_center_y - nose_tip[1]
        expected_nose_to_mouth = eye_distance * 0.6  # Approximate ratio
        pitch_ratio = (nose_to_mouth_y - expected_nose_to_mouth) / expected_nose_to_mouth if expected_nose_to_mouth > 0 else 0
        pitch_angle = pitch_ratio * 20  # Approximate conversion to degrees
        
        # Estimate roll (tilt rotation)
        eye_slope = (right_eye_inner[1] - left_eye_inner[1]) / (right_eye_inner[0] - left_eye_inner[0]) if (right_eye_inner[0] - left_eye_inner[0]) != 0 else 0
        roll_angle = np.degrees(np.arctan(eye_slope))
        
        pose_info = {
            'yaw': yaw_angle,
            'pitch': pitch_angle,
            'roll': roll_angle,
            'eye_distance': eye_distance,
            'face_center': (face_center_x, face_center_y)
        }
        
        logging.info(f"MEDIAPIPE_POSE: Yaw: {yaw_angle:.1f}°, Pitch: {pitch_angle:.1f}°, Roll: {roll_angle:.1f}°")
        
        # Define thresholds for acceptable pose
        MAX_YAW = int(os.getenv("MAX_YAW", 40))
        MAX_PITCH = int(os.getenv("MAX_PITCH", 30))
        MAX_ROLL = int(os.getenv("MAX_ROLL", 25))
        
        if abs(yaw_angle) > int(MAX_YAW):
            return False, f"Excessive yaw rotation: {yaw_angle:.1f}° (max: {MAX_YAW}°)", pose_info
        
        if abs(pitch_angle) > int(MAX_PITCH):
            return False, f"Excessive pitch rotation: {pitch_angle:.1f}° (max: {MAX_PITCH}°)", pose_info
        
        if abs(roll_angle) > int(MAX_ROLL):
            return False, f"Excessive roll rotation: {roll_angle:.1f}° (max: {MAX_ROLL}°)", pose_info
        
        return True, "Good pose for recognition", pose_info
        
    except Exception as e:
        logging.info(f"Error analyzing MediaPipe pose: {e}")
        return False, f"Pose analysis failed: {str(e)}", None