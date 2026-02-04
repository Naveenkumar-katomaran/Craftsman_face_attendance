import os
import logging
import datetime
import json
import cv2
import numpy as np

# Global variables for exclusion zones
exclusion_zones = []  # List of polygons, each polygon is a list of points [(x1,y1), (x2,y2), ...]
current_polygon = []  # Points for the polygon currently being drawn
drawing = False
setup_frame = None

def setup_exclusion_zones(cap, camera_name):
    """Load exclusion zones from config or allow user to draw new ones"""
    global exclusion_zones, setup_frame, current_polygon
    
    # First, try to load existing config
    existing_zones = load_exclusion_zones_config(camera_name)
    if existing_zones is not None:
        logging.info(f"✓ Using existing ROI zones config for {camera_name} ({len(existing_zones)} zones)")
        exclusion_zones = existing_zones
        return exclusion_zones
    
    # No config found - proceed with manual setup
    logging.info(f"No ROI zones config found for {camera_name} - starting manual setup")
    exclusion_zones = []
    current_polygon = []
    
    # Get the first frame for setup
    if hasattr(cap, 'last_frame') and cap.last_frame is not None:
        # For ThreadedCamera, use the last frame
        frame = cap.last_frame.copy()
    else:
        # For regular VideoCapture
        ret, frame = cap.read()
        if not ret or frame is None:
            logging.error("Could not read first frame for ROI zone setup")
            return []
    
    setup_frame = frame.copy()
    original_frame = frame.copy()
    
    # Create window and set mouse callback
    cv2.namedWindow("Setup ROI Zones", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Setup ROI Zones", draw_exclusion_zone)
    
    logging.info("=== ROI ZONE SETUP ===")
    logging.info("Instructions:")
    logging.info("1. Left-click to add points to draw a polygon")
    logging.info("2. Right-click or press 'c' to complete current polygon")
    logging.info("3. Press 'r' to reset all zones")
    logging.info("4. Press 'u' to undo last zone")
    logging.info("5. Press SPACE to finish setup")
    logging.info("6. Press 'q' to quit")
    
    while True:
        # Create display frame
        display_frame = original_frame.copy()
        
        # Draw existing exclusion zones (polygons)
        for i, polygon in enumerate(exclusion_zones):
            if len(polygon) >= 3:  # Need at least 3 points for a polygon
                # Convert to numpy array for cv2.polylines
                pts = np.array(polygon, np.int32)
                pts = pts.reshape((-1, 1, 2))
                # Draw filled polygon with transparency (using overlay)
                overlay = display_frame.copy()
                cv2.fillPoly(overlay, [pts], (0, 0, 255))
                cv2.addWeighted(overlay, 0.3, display_frame, 0.7, 0, display_frame)
                # Draw polygon outline
                cv2.polylines(display_frame, [pts], True, (0, 0, 255), 2)
                # Draw zone label at first point
                if polygon:
                    label_pos = polygon[0]
                    cv2.putText(display_frame, f"Zone {i+1}", (label_pos[0], label_pos[1]-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw current polygon being drawn
        if current_polygon:
            if len(current_polygon) > 1:
                # Draw lines between points
                for i in range(len(current_polygon) - 1):
                    cv2.line(display_frame, current_polygon[i], current_polygon[i+1], (255, 0, 0), 2)
            # Draw all points
            for point in current_polygon:
                cv2.circle(display_frame, point, 5, (255, 0, 0), -1)
        
        # Add instructions overlay
        cv2.putText(display_frame, f"ROI Zones: {len(exclusion_zones)} | Points: {len(current_polygon)}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "L-Click: Add Point | R-Click/C: Complete | SPACE: Finish | R: Reset | U: Undo | Q: Quit", 
                (10, display_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
        cv2.resizeWindow("Setup ROI Zones", 800,600)
        cv2.imshow("Setup ROI Zones", display_frame) 
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord(' '):  # Space - finish setup
            # Complete current polygon if there are points
            if len(current_polygon) >= 3:
                exclusion_zones.append(current_polygon.copy())
                current_polygon.clear()
            break
        elif key == ord('c'):  # Complete current polygon
            if len(current_polygon) >= 3:
                exclusion_zones.append(current_polygon.copy())
                logging.info(f"Completed polygon with {len(current_polygon)} points")
                current_polygon.clear()
            else:
                logging.info("Need at least 3 points to complete a polygon")
        elif key == ord('r'):  # Reset all zones
            exclusion_zones = []
            current_polygon = []
            logging.info("Reset all exclusion zones")
        elif key == ord('u'):  # Undo last zone or last point
            if current_polygon:
                # Remove last point from current polygon
                current_polygon.pop()
                logging.info(f"Removed last point, {len(current_polygon)} points remaining")
            elif exclusion_zones:
                removed = exclusion_zones.pop()
                logging.info(f"Removed exclusion zone with {len(removed)} points")
        elif key == ord('q'):  # Quit
            cv2.destroyAllWindows()
            return None
    
    cv2.destroyWindow("Setup ROI Zones")
    
    if exclusion_zones:
        logging.info(f"Setup complete! Created {len(exclusion_zones)} exclusion zones:")
        for i, polygon in enumerate(exclusion_zones):
            logging.info(f"  Zone {i+1}: {len(polygon)} points - {polygon}")
    else:
        logging.info("No exclusion zones created - user chose no zones for this camera")
    
    # Always save the configuration (even if empty) to remember user's choice
    save_exclusion_zones_config(exclusion_zones, camera_name)
    
    return exclusion_zones

def load_exclusion_zones_config(camera_name):
    """Load exclusion zones from JSON config file"""
    try:
        print(f"🔍 Loading ROI zones config for {camera_name}")
        config_dir = "configs"
        config_file = os.path.join(config_dir, f"{camera_name}_ROI_zones.json")
        
        if not os.path.exists(config_file):
            logging.info(f"No ROI zones config found for {camera_name}")
            return None
        
        with open(config_file, 'r') as f:
            config_data = json.load(f)
        
        exclusion_zones = config_data.get("exclusion_zones", [])
        
        # Convert old rectangle format to polygon format for backward compatibility
        converted_zones = []
        for zone in exclusion_zones:
            if len(zone) == 4 and all(isinstance(x, (int, float)) for x in zone):
                # Old rectangle format: (x1, y1, x2, y2) -> convert to polygon
                x1, y1, x2, y2 = map(int, zone)
                polygon = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                converted_zones.append(polygon)
                logging.info(f"Converted rectangle zone to polygon: {zone} -> {polygon}")
            elif isinstance(zone, list) and len(zone) >= 3:
                # New polygon format: list of points
                # Ensure points are tuples
                polygon = [tuple(p) if isinstance(p, list) else p for p in zone]
                converted_zones.append(polygon)
            else:
                logging.warning(f"Invalid zone format, skipping: {zone}")
        
        exclusion_zones = converted_zones
        
        if exclusion_zones:
            logging.info(f"Loaded {len(exclusion_zones)} ROI zones from config for {camera_name}")
            for i, polygon in enumerate(exclusion_zones):
                logging.info(f"  Zone {i+1}: {len(polygon)} points")
        else:
            logging.info(f"No ROI zones found in config for {camera_name}")
        
        return exclusion_zones
    except Exception as e:
        logging.error(f"Failed to load ROI zones config: {e}")
        return None
    
def draw_exclusion_zone(event, x, y, flags, param):
    global current_polygon, exclusion_zones
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Left click: Add point to current polygon
        current_polygon.append((x, y))
        logging.info(f"Added point ({x}, {y}) to polygon. Total points: {len(current_polygon)}")
    
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Right click: Complete current polygon
        if len(current_polygon) >= 3:
            exclusion_zones.append(current_polygon.copy())
            logging.info(f"Completed polygon with {len(current_polygon)} points")
            current_polygon = []
        else:
            logging.info("Need at least 3 points to complete a polygon")

def save_exclusion_zones_config(exclusion_zones, camera_name):
    """Save exclusion zones to a JSON config file"""
    try:
        config_dir = "configs"
        os.makedirs(config_dir, exist_ok=True)
        
        config_file = os.path.join(config_dir, f"{camera_name}_ROI_zones.json")
        config_data = {
            "camera_name": camera_name,
            "exclusion_zones": exclusion_zones,
            "created_at": datetime.datetime.now().isoformat(),
            "last_updated": datetime.datetime.now().isoformat()
        }
        
        with open(config_file, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        logging.info(f"Saved ROI zones config to: {config_file}")
        return True
    except Exception as e:
        logging.error(f"Failed to save ROI zones config: {e}")
        return False

def is_face_in_exclusion_zone(face_bbox, exclusion_zones):
    """Check if a face bounding box overlaps with any exclusion zone (polygon)"""
    if not exclusion_zones:
        return False
    
    fx1, fy1, fx2, fy2 = map(int, face_bbox)
    face_center = ((fx1 + fx2) // 2, (fy1 + fy2) // 2)
    face_area = (fx2 - fx1) * (fy2 - fy1)
    
    # Face bbox corners
    face_corners = [
        (fx1, fy1),  # Top-left
        (fx2, fy1),  # Top-right
        (fx2, fy2),  # Bottom-right
        (fx1, fy2)   # Bottom-left
    ]
    
    for polygon in exclusion_zones:
        if len(polygon) < 3:
            continue
        
        # Convert polygon to numpy array for cv2.pointPolygonTest
        polygon_pts = np.array(polygon, np.int32)
        
        # Check if face center is inside polygon
        center_dist = cv2.pointPolygonTest(polygon_pts, face_center, False)
        if center_dist >= 0:  # Center is inside or on edge
            return True
        
        # Check if any face corner is inside polygon
        corners_inside = 0
        for corner in face_corners:
            corner_dist = cv2.pointPolygonTest(polygon_pts, corner, False)
            if corner_dist >= 0:
                corners_inside += 1
        
        # If 2 or more corners are inside, consider it excluded
        if corners_inside >= 2:
            return True
        
        # Check if any polygon point is inside face bbox (for partial overlap)
        # This handles cases where polygon partially overlaps face
        polygon_points_inside = 0
        for poly_point in polygon:
            px, py = poly_point
            if fx1 <= px <= fx2 and fy1 <= py <= fy2:
                polygon_points_inside += 1
        
        # If significant portion of polygon is inside face bbox
        if polygon_points_inside >= 2:
            return True
        
        # Check if polygon edges intersect with face bbox
        # This is a more complex check - for now, we'll use a simpler approach
        # by checking if the bounding box of the polygon overlaps significantly
        poly_x_coords = [p[0] for p in polygon]
        poly_y_coords = [p[1] for p in polygon]
        poly_x1, poly_x2 = min(poly_x_coords), max(poly_x_coords)
        poly_y1, poly_y2 = min(poly_y_coords), max(poly_y_coords)
        
        # Calculate intersection area of bounding boxes
        overlap_x1 = max(fx1, poly_x1)
        overlap_y1 = max(fy1, poly_y1)
        overlap_x2 = min(fx2, poly_x2)
        overlap_y2 = min(fy2, poly_y2)
        
        if overlap_x1 < overlap_x2 and overlap_y1 < overlap_y2:
            overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
            # If overlap is more than 30% of face area, consider it excluded
            if overlap_area > 0.3 * face_area:
                return True
    
    return False

def build_roi_frame(frame, exclusion_zones):
    """
    Create a masked frame limited to the union bounding box of all exclusion polygons.
    Returns (roi_frame, (offset_x, offset_y), used_roi_flag).
    """
    if frame is None or frame.size == 0 or not exclusion_zones:
        return frame, (0, 0), False
    
    valid_polygons = [np.array(polygon, dtype=np.int32) for polygon in exclusion_zones if len(polygon) >= 3]
    if not valid_polygons:
        return frame, (0, 0), False
    
    # Stack all points to compute the bounding rectangle for every polygon combined
    all_points = np.vstack(valid_polygons)
    frame_height, frame_width = frame.shape[:2]
    x_min = max(int(all_points[:, 0].min()), 0)
    y_min = max(int(all_points[:, 1].min()), 0)
    x_max = min(int(all_points[:, 0].max()), frame_width)
    y_max = min(int(all_points[:, 1].max()), frame_height)
    
    if x_max <= x_min or y_max <= y_min:
        return frame, (0, 0), False
    
    roi_frame = frame[y_min:y_max, x_min:x_max].copy()
    mask = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
    
    offset = np.array([x_min, y_min], dtype=np.int32)
    for polygon in valid_polygons:
        shifted = polygon - offset
        cv2.fillPoly(mask, [shifted], 255)
    
    masked_frame = cv2.bitwise_and(roi_frame, roi_frame, mask=mask)
    return masked_frame, (x_min, y_min), True