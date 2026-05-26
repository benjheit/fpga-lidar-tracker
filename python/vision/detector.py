# =============================================================================
# detector.py
# Phase 5 - Human Detection via Webcam + MediaPipe
#
# What this does:
#   - Captures live video from the Logitech C270 webcam
#   - Runs MediaPipe Pose to detect a human in the frame
#   - Draws bounding box, skeleton, and centroid on detected person
#   - Calculates tracking metrics that will feed the PID loop in Phase 6:
#       x_error, y_error     : pixel distance from frame center
#       x_norm, y_norm       : normalized error (-1.0 to 1.0) for PID input
#       shoulder_width       : rough distance proxy (wider = closer)
#       fps                  : real-time performance monitor
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

import cv2
import mediapipe as mp
import time

# -----------------------------------------------------------------------------
# MediaPipe Setup
# Pose detects 33 body landmarks. We use them to build a bounding box,
# find the centroid, and extract specific points like shoulders.
# -----------------------------------------------------------------------------
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

pose = mp_pose.Pose(
    static_image_mode=False,        # Video mode - uses tracking between frames
    min_detection_confidence=0.5,   # Minimum confidence to initially detect
    min_tracking_confidence=0.5     # Minimum confidence to keep tracking
)

# -----------------------------------------------------------------------------
# Webcam Setup
# -----------------------------------------------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam. Try changing VideoCapture(0) to (1).")
    exit()

print("Webcam opened. Press 'q' to quit.")

# -----------------------------------------------------------------------------
# FPS Tracking Variables
# We measure real elapsed time between frames to get accurate FPS
# -----------------------------------------------------------------------------
prev_time = time.time()
fps = 0.0

# -----------------------------------------------------------------------------
# Color Palette (BGR format)
# Defined once here so the UI is consistent and easy to restyle
# -----------------------------------------------------------------------------
COLOR_GREEN  = (0, 255, 0)      # Bounding box
COLOR_RED    = (0, 0, 255)      # Person centroid dot
COLOR_BLUE   = (255, 80, 0)     # Frame center crosshair
COLOR_YELLOW = (0, 255, 255)    # Error line + text
COLOR_WHITE  = (255, 255, 255)  # General text
COLOR_ORANGE = (0, 165, 255)    # Shoulder width indicator
COLOR_DARK   = (20, 20, 20)     # Text background panels

# -----------------------------------------------------------------------------
# Helper: Draw a semi-transparent filled rectangle (for text panels)
# OpenCV doesn't support true transparency, so we blend two layers
# -----------------------------------------------------------------------------
def draw_panel(frame, x, y, w, h, color=COLOR_DARK, alpha=0.5):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

# -----------------------------------------------------------------------------
# Helper: Draw text with a dark background for readability
# -----------------------------------------------------------------------------
def draw_label(frame, text, x, y, color=COLOR_WHITE, scale=0.6, thickness=1):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to grab frame.")
        break

    # -------------------------------------------------------------------------
    # FPS Calculation
    # Measured each frame using wall clock time
    # -------------------------------------------------------------------------
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time + 1e-9)  # +epsilon avoids div by zero
    prev_time = curr_time

    # -------------------------------------------------------------------------
    # Frame geometry - used for error calculations and crosshair
    # -------------------------------------------------------------------------
    frame_h, frame_w, _ = frame.shape
    frame_cx = frame_w // 2
    frame_cy = frame_h // 2

    # -------------------------------------------------------------------------
    # MediaPipe Pose Detection
    # Must convert BGR (OpenCV default) to RGB before processing
    # -------------------------------------------------------------------------
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    # -------------------------------------------------------------------------
    # Default metric values (shown when no person is detected)
    # -------------------------------------------------------------------------
    x_error = y_error = 0
    x_norm  = y_norm  = 0.0
    shoulder_width_px = 0
    tracking = False

    if results.pose_landmarks:
        tracking = True
        landmarks = results.pose_landmarks.landmark

        # ---------------------------------------------------------------------
        # Bounding Box
        # Scan all 33 landmarks to find the min/max pixel coordinates
        # ---------------------------------------------------------------------
        x_coords = [lm.x * frame_w for lm in landmarks]
        y_coords = [lm.y * frame_h for lm in landmarks]
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        # Draw bounding box
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), COLOR_GREEN, 2)

        # ---------------------------------------------------------------------
        # Person Centroid
        # Center of the bounding box - this is what the servo will aim at
        # ---------------------------------------------------------------------
        person_cx = (x_min + x_max) // 2
        person_cy = (y_min + y_max) // 2
        cv2.circle(frame, (person_cx, person_cy), 6, COLOR_RED, -1)

        # ---------------------------------------------------------------------
        # Tracking Error (pixel space)
        # Positive x_error = person is RIGHT of center -> pan right
        # Negative x_error = person is LEFT of center  -> pan left
        # Positive y_error = person is BELOW center    -> tilt down
        # Negative y_error = person is ABOVE center    -> tilt up
        # ---------------------------------------------------------------------
        x_error = person_cx - frame_cx
        y_error = person_cy - frame_cy

        # ---------------------------------------------------------------------
        # Normalized Error (-1.0 to 1.0)
        # Divides pixel error by half the frame size
        # This is the format a PID controller expects - hardware-independent
        # x_norm =  1.0 means person is at the far right edge
        # x_norm = -1.0 means person is at the far left edge
        # ---------------------------------------------------------------------
        x_norm = x_error / (frame_w / 2)
        y_norm = y_error / (frame_h / 2)

        # Clamp to [-1, 1] in case landmarks go slightly outside frame
        x_norm = max(-1.0, min(1.0, x_norm))
        y_norm = max(-1.0, min(1.0, y_norm))

        # ---------------------------------------------------------------------
        # Shoulder Width (distance proxy)
        # Uses landmarks 11 (left shoulder) and 12 (right shoulder)
        # Wider shoulder width in pixels = person is closer to the camera
        # This gives a rough depth estimate before LiDAR arrives
        # When LiDAR is integrated, this will be replaced by mm distance
        # ---------------------------------------------------------------------
        lm_left_shoulder  = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        lm_right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        ls_x = int(lm_left_shoulder.x  * frame_w)
        rs_x = int(lm_right_shoulder.x * frame_w)
        ls_y = int(lm_left_shoulder.y  * frame_h)
        rs_y = int(lm_right_shoulder.y * frame_h)

        shoulder_width_px = abs(rs_x - ls_x)

        # Draw shoulder line in orange
        cv2.line(frame, (ls_x, ls_y), (rs_x, rs_y), COLOR_ORANGE, 2)
        cv2.circle(frame, (ls_x, ls_y), 5, COLOR_ORANGE, -1)
        cv2.circle(frame, (rs_x, rs_y), 5, COLOR_ORANGE, -1)

        # ---------------------------------------------------------------------
        # Error Vector Line
        # Visual line from frame center to person centroid
        # Length and direction shows how much correction is needed
        # ---------------------------------------------------------------------
        cv2.line(frame, (frame_cx, frame_cy), (person_cx, person_cy), COLOR_YELLOW, 2)

        # Draw the pose skeleton
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_draw_styles.get_default_pose_landmarks_style()
        )

    # -------------------------------------------------------------------------
    # Frame Center Crosshair (always visible)
    # This is the "target" the servo system tries to keep the person on
    # -------------------------------------------------------------------------
    ch_size = 20
    cv2.line(frame, (frame_cx - ch_size, frame_cy), (frame_cx + ch_size, frame_cy), COLOR_BLUE, 1)
    cv2.line(frame, (frame_cx, frame_cy - ch_size), (frame_cx, frame_cy + ch_size), COLOR_BLUE, 1)
    cv2.circle(frame, (frame_cx, frame_cy), 3, COLOR_BLUE, -1)

    # -------------------------------------------------------------------------
    # Status Badge (top center)
    # -------------------------------------------------------------------------
    status_text  = "TRACKING" if tracking else "SEARCHING"
    status_color = COLOR_GREEN if tracking else COLOR_RED
    badge_x = frame_cx - 60
    draw_panel(frame, badge_x - 5, 8, 130, 28)
    draw_label(frame, status_text, badge_x, 28, status_color, scale=0.7, thickness=2)

    # -------------------------------------------------------------------------
    # Metrics Panel (top left)
    # -------------------------------------------------------------------------
    draw_panel(frame, 5, 5, 210, 120)

    draw_label(frame, f"FPS:      {fps:5.1f}",          10, 25,  COLOR_WHITE)
    draw_label(frame, f"X err:    {x_error:+4d} px",    10, 48,  COLOR_YELLOW)
    draw_label(frame, f"Y err:    {y_error:+4d} px",    10, 71,  COLOR_YELLOW)
    draw_label(frame, f"X norm:   {x_norm:+.2f}",       10, 94,  COLOR_YELLOW)
    draw_label(frame, f"Y norm:   {y_norm:+.2f}",       10, 117, COLOR_YELLOW)

    # -------------------------------------------------------------------------
    # Distance Proxy Panel (bottom left)
    # -------------------------------------------------------------------------
    draw_panel(frame, 5, frame_h - 50, 230, 42)
    draw_label(frame, f"Shoulder: {shoulder_width_px:3d} px  (dist proxy)",
               10, frame_h - 28, COLOR_ORANGE)
    draw_label(frame, "LiDAR: not connected",
               10, frame_h - 10, (100, 100, 100), scale=0.45)

    # -------------------------------------------------------------------------
    # Show frame
    # -------------------------------------------------------------------------
    cv2.imshow("LiDAR Tracker - Human Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------------
cap.release()
cv2.destroyAllWindows()
print("Webcam released. Done.")