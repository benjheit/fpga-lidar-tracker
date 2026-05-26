# =============================================================================
# main.py
# Sensor Fusion Entry Point - Camera + LiDAR + (FPGA when ready)
#
# Architecture:
#   SharedState    - thread-safe data bus all modules read/write
#   CameraThread   - runs MediaPipe human detection, writes person angle
#   LidarThread    - runs point cloud sweep, writes cluster data
#   FusionThread   - fuses both, renders radar + camera windows
#
# Scalability notes (search "PHASE" to find every future hookup point):
#   PHASE 2 - swap simulated LiDAR for real UART serial data (1 line)
#   PHASE 3 - enable servo PWM commands over UART to FPGA (1 function)
#   PHASE 6 - enable PID loop to drive servo_pan/tilt_deg (1 flag)
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

import os
import warnings
warnings.filterwarnings("ignore")
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"
import cv2
import numpy as np
import math
import time
import random
import threading
from sklearn.cluster import DBSCAN
import mediapipe as mp
from python.tracking.pid import PIDController
import config
from python.tracking.logger import TrackingLogger
from python.vision.ai_analyst import AIAnalyst
import winsound    # Windows audio alerts
import os

# =============================================================================
# Shared State (Data Bus)
# All threads read and write through this object.
# threading.Lock() ensures no two threads corrupt data simultaneously.
# =============================================================================

class SharedState:
    def __init__(self):
        self.lock = threading.Lock()

        # --- Camera outputs ---
        self.person_detected   = False
        self.person_angle_deg  = 0.0    # Horizontal angle of person (-90 to +90)
        self.x_norm            = 0.0    # Normalized horizontal error (-1 to 1)
        self.y_norm            = 0.0    # Normalized vertical error (-1 to 1)
        self.x_error_px        = 0      # Pixel error from frame center
        self.y_error_px        = 0      # Pixel error from frame center
        self.shoulder_width_px = 0      # Distance proxy from camera
        self.camera_frame      = None   # Latest annotated camera frame
        self.radar_frame       = None   # Latest radar frame

        # --- LiDAR outputs ---
        self.clusters          = {}     # DBSCAN clusters {id: {centroid, dist_mm}}
        self.current_angle_deg = 0.0    # Current sweep angle
        self.current_dist_mm   = 0.0    # Filtered distance at current angle
        self.raw_dist_mm       = 0      # Raw distance at current angle
        self.points            = []     # Filtered point history
        self.raw_points        = []     # Raw point history

        # --- Fusion outputs ---
        self.person_dist_mm    = None   # LiDAR distance at person's angle (None if unknown)
        self.person_cluster_id = None   # Which cluster ID is the person

        # --- Servo state (written by PID in Phase 6, sent to FPGA in Phase 3) ---
        self.servo_pan_deg     = 90.0   # 0-180, 90=center
        self.servo_tilt_deg    = 90.0   # 0-180, 90=center

        # --- System flags ---
        # PHASE 2: set lidar_mode = "uart" when FPGA arrives
        self.lidar_mode        = "simulated"    # "simulated" | "uart"
        # PHASE 3: set uart_connected = True when Basys3 plugged in
        self.uart_connected    = False
        # PHASE 6: set pid_enabled = True to activate tracking loop
        self.pid_enabled       = False
        self.servo_pan_display  = 90.0  # For HUD display
        self.servo_tilt_display = 90.0  # For HUD display

        self.running           = True   # Set False to stop all threads

    def stop(self):
        with self.lock:
            self.running = False

    def is_running(self):
        with self.lock:
            return self.running


# =============================================================================
# Home Defense Monitor
# Tracks dwell time, zone violations, snapshots, and audio alerts
# =============================================================================

class HomeDefenseMonitor:
    def __init__(self):
        self.detection_start   = None   # When person was first detected
        self.dwell_time        = 0.0    # Seconds person has been in frame
        self.last_snapshot_time = 0     # Prevent snapshot spam
        self.last_alert_time   = 0      # Prevent audio spam
        self.snapshot_count    = 0

        # Ensure snapshot directory exists
        os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)

    def update(self, person_detected, frame, alert_level):
        """
        Call every frame with current detection state.
        Returns dict of home defense metrics.
        """
        now = time.time()

        # Dwell time tracking
        if person_detected:
            if self.detection_start is None:
                self.detection_start = now
            self.dwell_time = now - self.detection_start
        else:
            self.detection_start = None
            self.dwell_time      = 0.0

        # Dwell threat level
        dwell_threat = "CLEAR"
        if self.dwell_time >= config.DWELL_TIME_ALERT:
            dwell_threat = "HIGH"
        elif self.dwell_time >= config.DWELL_TIME_WARNING:
            dwell_threat = "WARNING"

        # Snapshot on HIGH alert (max one per 10 seconds)
        if (alert_level == "HIGH" and
                config.SNAPSHOT_ON_HIGH and
                frame is not None and
                now - self.last_snapshot_time > 10):
            self._save_snapshot(frame)
            self.last_snapshot_time = now

        # Audio alert on HIGH (max one per 5 seconds)
        if (alert_level == "HIGH" and
                config.AUDIO_ALERT_ENABLED and
                now - self.last_alert_time > 5):
            try:
                winsound.Beep(config.AUDIO_ALERT_FREQ, config.AUDIO_ALERT_DUR)
            except Exception:
                pass
            self.last_alert_time = now

        return {
            "dwell_time":   self.dwell_time,
            "dwell_threat": dwell_threat,
            "snapshots":    self.snapshot_count
        }

    def _save_snapshot(self, frame):
        """Save timestamped snapshot to assets/snapshots/"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path      = os.path.join(
            config.SNAPSHOT_DIR, f"alert_{timestamp}.jpg"
        )
        cv2.imwrite(path, frame)
        self.snapshot_count += 1
        print(f"[Defense] Snapshot saved: {path}")

    def get_zone(self, x_norm):
        """
        Returns zone name based on normalized horizontal position.
        x_norm: -1.0 (far left) to +1.0 (far right)
        Converted to 0.0-1.0 scale for zone comparison.
        """
        pos = (x_norm + 1.0) / 2.0     # Convert -1..1 to 0..1
        if pos <= config.ZONE_SAFE_MAX:
            return "SAFE"
        elif pos >= config.ZONE_ALERT_MIN:
            return "ALERT"
        else:
            return "WARNING"

# =============================================================================
# Configuration
# =============================================================================

# --- Radar display ---
RADAR_W      = config.RADAR_W
RADAR_H      = config.RADAR_H
CENTER_X     = RADAR_W // 2
CENTER_Y     = RADAR_H - 80
MAX_DIST_MM  = config.MAX_DIST_MM
MIN_DIST_MM  = config.MIN_DIST_MM
SCALE        = config.RADAR_SCALE
PAN_MIN_DEG  = config.PAN_MIN_DEG
PAN_MAX_DEG  = config.PAN_MAX_DEG
SWEEP_SPEED  = config.SWEEP_SPEED_DEG_S
MAX_POINTS   = config.MAX_POINTS
DBSCAN_EPS   = config.DBSCAN_EPS
DBSCAN_MIN   = config.DBSCAN_MIN_SAMPLES

# --- Camera display ---
CAM_W        = config.CAMERA_W
CAM_H        = config.CAMERA_H

# --- Field of view ---
# Logitech C270 horizontal FOV is ~60 degrees
# x_norm=1.0 maps to +30deg, x_norm=-1.0 maps to -30deg
CAMERA_HFOV_DEG = config.CAMERA_HFOV_DEG

# =============================================================================
# Colors (BGR)
# =============================================================================
COLOR_BG           = (10,  20,  10)
COLOR_GRID         = (0,   60,  0)
COLOR_GRID_TEXT    = (0,   100, 0)
COLOR_SWEEP        = (0,   200, 50)
COLOR_ORIGIN       = (0,   255, 0)
COLOR_TEXT         = (0,   220, 0)
COLOR_WARN         = (0,   100, 255)
COLOR_AXIS         = (0,   40,  0)
COLOR_RAW          = (0,   80,  80)
COLOR_FILTERED     = (0,   255, 180)
COLOR_PERSON_ARC   = (0,   255, 255)    # Cyan arc showing camera FOV on radar
COLOR_PERSON_LABEL = (0,   255, 255)
COLOR_POINT_NEAR   = (0,   255, 100)
COLOR_POINT_MID    = (0,   200, 255)
COLOR_POINT_FAR    = (0,   80,  255)

CLUSTER_COLORS = [
    (0,   255, 255),
    (0,   165, 255),
    (255, 0,   255),
    (255, 255, 0  ),
    (128, 0,   255),
    (0,   255, 128),
    (255, 128, 0  ),
]

ALERT_COLORS = {
    "LOW":    (0,   255, 0  ),
    "MEDIUM": (0,   165, 255),
    "HIGH":   (0,   0,   255),
    "NONE":   (80,  80,  80 ),
}

# =============================================================================
# Kalman Filter (1D) - same as point_cloud.py
# =============================================================================

class KalmanFilter1D:
    def __init__(self, process_noise=10.0, measurement_noise=80.0):
        self.x = None
        self.P = 1000.0
        self.Q = process_noise
        self.R = measurement_noise

    def update(self, measurement):
        if self.x is None:
            self.x = measurement
            return self.x
        P_pred = self.P + self.Q
        K      = P_pred / (P_pred + self.R)
        self.x = self.x + K * (measurement - self.x)
        self.P = (1 - K) * P_pred
        return self.x

# =============================================================================
# Simulated LiDAR Scene
# PHASE 2: replace simulate_lidar_reading() with read_uart_distance()
# =============================================================================

SIMULATED_OBJECTS = [
    {"angle_deg": -75, "dist_mm": 800,  "spread": 5,  "noise": 30},
    {"angle_deg": -50, "dist_mm": 1500, "spread": 8,  "noise": 50},
    {"angle_deg":  55, "dist_mm": 2200, "spread": 6,  "noise": 80},
    {"angle_deg":  78, "dist_mm": 1000, "spread": 4,  "noise": 25},
]

def simulate_lidar_reading(angle_deg):
    for obj in SIMULATED_OBJECTS:
        if abs(angle_deg - obj["angle_deg"]) <= obj["spread"]:
            noise = random.randint(-obj["noise"], obj["noise"])
            return max(MIN_DIST_MM, obj["dist_mm"] + noise)
    return random.randint(2800, MAX_DIST_MM)

# PHASE 2: uncomment and fill in port when FPGA arrives
# import serial
# uart = serial.Serial('COM3', 115200, timeout=0.1)
# def read_uart_distance():
#     line = uart.readline().decode().strip()
#     return int(line) if line.isdigit() else None

# =============================================================================
# Coordinate Helpers
# =============================================================================

def polar_to_pixel(angle_deg, dist_mm):
    dist_px = dist_mm * SCALE
    rad     = math.radians(angle_deg)
    px      = int(CENTER_X + dist_px * math.sin(rad))
    py      = int(CENTER_Y - dist_px * math.cos(rad))
    return (px, py)

def point_color(dist_mm):
    if dist_mm < 1000:
        return COLOR_POINT_NEAR
    elif dist_mm < 2500:
        return COLOR_POINT_MID
    return COLOR_POINT_FAR

# =============================================================================
# DBSCAN Clustering
# =============================================================================

def run_dbscan(points):
    if len(points) < DBSCAN_MIN:
        return {}
    coords = np.array([(p[0], p[1]) for p in points])
    db     = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN).fit(coords)
    labels = db.labels_
    raw    = {}
    for label, point in zip(labels, points):
        if label == -1:
            continue
        if label not in raw:
            raw[label] = {"points": [], "dist_mm_sum": 0}
        raw[label]["points"].append(point)
        raw[label]["dist_mm_sum"] += point[2]
    result = {}
    for label, data in raw.items():
        pts    = data["points"]
        cx     = int(np.mean([p[0] for p in pts]))
        cy     = int(np.mean([p[1] for p in pts]))
        result[label] = {
            "points":   pts,
            "centroid": (cx, cy),
            "dist_mm":  data["dist_mm_sum"] / len(pts),
            "count":    len(pts),
            "is_person": False      # Fusion thread sets this True when confirmed
        }
    return result

# =============================================================================
# Draw Helpers
# =============================================================================

def draw_panel(canvas, x, y, w, h, alpha=0.6):
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (0,0,0), -1)
    cv2.addWeighted(overlay, alpha, canvas, 1-alpha, 0, canvas)

def draw_grid(canvas):
    for dist_mm in [500, 1000, 2000, 3000, 4000]:
        r = int(dist_mm * SCALE)
        cv2.ellipse(canvas, (CENTER_X, CENTER_Y), (r, r), 0, 180, 360, COLOR_GRID, 1)
        label = f"{dist_mm}mm" if dist_mm < 1000 else f"{dist_mm//1000}.{(dist_mm%1000)//100}m"
        cv2.putText(canvas, label, (CENTER_X+5, CENTER_Y-r+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)
    for a in range(PAN_MIN_DEG, PAN_MAX_DEG+1, 30):
        ep = polar_to_pixel(a, MAX_DIST_MM)
        cv2.line(canvas, (CENTER_X, CENTER_Y), ep, COLOR_GRID, 1)
        lp = polar_to_pixel(a, MAX_DIST_MM+150)
        cv2.putText(canvas, f"{a}°", (lp[0]-10, lp[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)
    cv2.line(canvas,
             (CENTER_X - int(MAX_DIST_MM*SCALE), CENTER_Y),
             (CENTER_X + int(MAX_DIST_MM*SCALE), CENTER_Y),
             COLOR_AXIS, 1)
    cv2.circle(canvas, (CENTER_X, CENTER_Y), 5, COLOR_ORIGIN, -1)
    cv2.putText(canvas, "SENSOR", (CENTER_X+8, CENTER_Y+5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)

# =============================================================================
# Camera Thread
# Runs MediaPipe pose detection, writes results to SharedState
# =============================================================================

def camera_thread(state):
    """
    Captures webcam frames, runs MediaPipe Pose + Hands + Segmentation.
    Writes to state: person_detected, person_angle_deg, x/y_norm,
                     x/y_error_px, shoulder_width_px, camera_frame
    
    Models running:
      - Pose           : 33 body landmarks + skeleton
      - Hands          : 21 landmarks per hand, up to 2 hands
      - Segmentation   : pixel-level body silhouette mask
    """
    mp_pose        = mp.solutions.pose
    mp_hands       = mp.solutions.hands
    mp_segment     = mp.solutions.selfie_segmentation
    mp_draw        = mp.solutions.drawing_utils
    mp_draw_styles = mp.solutions.drawing_styles

    # --- Initialize all three models ---
    pose = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=config.MEDIAPIPE_DETECTION_CONF,
        min_tracking_confidence=config.MEDIAPIPE_TRACKING_CONF
    )

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,                # Track both hands
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    )

    segmentor = mp_segment.SelfieSegmentation(
        model_selection=1               # 1 = landscape model, more accurate
    )

    # --- Webcam setup ---
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    if not cap.isOpened():
        print("[Camera] ERROR: Could not open webcam.")
        state.stop()
        return

    print("[Camera] Started.")
    prev_time      = time.time()
    frame_interval = 1.0 / config.CAMERA_FPS_CAP

    # Silhouette color — bright cyan glow
    SILHOUETTE_COLOR = np.array([0, 255, 255], dtype=np.uint8)

    while state.is_running():
        loop_start = time.time()
        ret, frame = cap.read()
        if not ret:
            continue

        curr_time = time.time()
        fps       = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        frame_h, frame_w, _ = frame.shape
        frame_cx = frame_w // 2
        frame_cy = frame_h // 2

        # Convert once — all models use RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False     # Performance optimization

        # --- Run all three models ---
        pose_result    = pose.process(rgb)
        hands_result   = hands.process(rgb)
        segment_result = segmentor.process(rgb)

        rgb.flags.writeable = True

        # ---------------------------------------------------------------
        # Segmentation silhouette
        # segment_result.segmentation_mask is a float32 mask (0.0 to 1.0)
        # Values close to 1.0 = person, close to 0.0 = background
        # We use it to draw a glowing colored outline around the body
        # ---------------------------------------------------------------
        if segment_result.segmentation_mask is not None:
            mask = segment_result.segmentation_mask

            # Threshold mask to binary (person vs background)
            binary_mask = (mask > 0.6).astype(np.uint8) * 255

            # Find edges of the mask using morphological operations
            # Dilate = expand mask slightly, subtract original = just the edge
            kernel       = np.ones((5, 5), np.uint8)
            dilated      = cv2.dilate(binary_mask, kernel, iterations=2)
            edge_mask    = cv2.subtract(dilated, binary_mask)

            # Apply cyan color to edge pixels only
            colored_edge = np.zeros_like(frame)
            colored_edge[edge_mask > 0] = SILHOUETTE_COLOR

            # Blend edge onto frame
            frame = cv2.addWeighted(frame, 1.0, colored_edge, 0.8, 0)

            # Optional: very subtle fill tint inside the person mask
            tint = np.zeros_like(frame)
            tint[binary_mask > 0] = [0, 40, 40]    # Very dark cyan tint
            frame = cv2.addWeighted(frame, 1.0, tint, 0.3, 0)

        # ---------------------------------------------------------------
        # Pose landmarks + skeleton
        # ---------------------------------------------------------------
        detected     = False
        x_err = y_err = 0
        x_norm = y_norm = 0.0
        shoulder_w   = 0
        person_angle = 0.0

        if pose_result.pose_landmarks:
            detected = True
            lms      = pose_result.pose_landmarks.landmark

            # Bounding box
            xs = [lm.x * frame_w for lm in lms]
            ys = [lm.y * frame_h for lm in lms]
            x_min, x_max = int(min(xs)), int(max(xs))
            y_min, y_max = int(min(ys)), int(max(ys))
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Centroid
            pcx = (x_min + x_max) // 2
            pcy = (y_min + y_max) // 2
            cv2.circle(frame, (pcx, pcy), 6, (0, 0, 255), -1)

            # Errors
            x_err  = pcx - frame_cx
            y_err  = pcy - frame_cy
            x_norm = max(-1.0, min(1.0, x_err / (frame_w / 2)))
            y_norm = max(-1.0, min(1.0, y_err / (frame_h / 2)))

            # Pan angle from camera FOV
            person_angle = x_norm * (CAMERA_HFOV_DEG / 2.0)

            # Shoulder width
            ls = lms[mp_pose.PoseLandmark.LEFT_SHOULDER]
            rs = lms[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            shoulder_w = abs(int(rs.x * frame_w) - int(ls.x * frame_w))

            # Error line
            cv2.line(frame, (frame_cx, frame_cy), (pcx, pcy), (0, 255, 255), 2)

            # Draw full pose skeleton with custom style
            # Use custom landmark style for better visibility
            landmark_style = {}
            connection_style = mp_draw.DrawingSpec(
                color=(0, 200, 255), thickness=2, circle_radius=1
            )
            point_style = mp_draw.DrawingSpec(
                color=(0, 255, 150), thickness=2, circle_radius=3
            )
            mp_draw.draw_landmarks(
                frame,
                pose_result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                point_style,
                connection_style
            )

        # ---------------------------------------------------------------
        # Hand landmarks — all 21 points per hand
        # ---------------------------------------------------------------
        if hands_result.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(hands_result.multi_hand_landmarks):

                # Get handedness label (Left/Right)
                if hands_result.multi_handedness:
                    # MediaPipe mirrors left/right from the camera's perspective
                    # so we flip the label to match the person's actual hands
                    raw_label = hands_result.multi_handedness[hand_idx].classification[0].label
                    label = "Left" if raw_label == "Right" else "Right"
                else:
                    label = "Hand"

                # Draw all 21 landmarks and connections
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(255, 100, 0),  thickness=2, circle_radius=4),
                    mp_draw.DrawingSpec(color=(255, 200, 0),  thickness=2, circle_radius=2)
                )

                # Label above wrist (landmark 0)
                wrist = hand_landmarks.landmark[0]
                wx    = int(wrist.x * frame_w)
                wy    = int(wrist.y * frame_h) - 15
                cv2.putText(frame, label, (wx, wy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

                # Draw fingertip dots (landmarks 4,8,12,16,20)
                fingertips = [4, 8, 12, 16, 20]
                for tip_idx in fingertips:
                    tip = hand_landmarks.landmark[tip_idx]
                    tx  = int(tip.x * frame_w)
                    ty  = int(tip.y * frame_h)
                    cv2.circle(frame, (tx, ty), 6, (0, 100, 255), -1)
                    cv2.circle(frame, (tx, ty), 8, (255, 200, 0), 1)

        # ---------------------------------------------------------------
        # Crosshair
        # ---------------------------------------------------------------
        cv2.line(frame, (frame_cx-20, frame_cy), (frame_cx+20, frame_cy), (255, 80, 0), 1)
        cv2.line(frame, (frame_cx, frame_cy-20), (frame_cx, frame_cy+20), (255, 80, 0), 1)

        # ---------------------------------------------------------------
        # Status badge
        # ---------------------------------------------------------------
        status       = "TRACKING" if detected else "SEARCHING"
        status_color = (0, 255, 0) if detected else (0, 0, 255)
        draw_panel(frame, frame_cx-65, 8, 130, 28)
        cv2.putText(frame, status, (frame_cx-58, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # ---------------------------------------------------------------
        # Metrics panel
        # ---------------------------------------------------------------
        draw_panel(frame, 5, 5, 215, 150)
        cv2.putText(frame, f"FPS:      {fps:5.1f}",            (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"X err:    {x_err:+4d} px",        (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, f"Y err:    {y_err:+4d} px",        (10, 71),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, f"X norm:   {x_norm:+.2f}",         (10, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, f"Angle:    {person_angle:+.1f} deg",(10, 117),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        hands_detected = len(hands_result.multi_hand_landmarks) if hands_result.multi_hand_landmarks else 0
        cv2.putText(frame, f"Hands:    {hands_detected}",       (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 1)

        # ---------------------------------------------------------------
        # Bottom panel
        # ---------------------------------------------------------------
        draw_panel(frame, 5, frame_h-50, 240, 42)
        cv2.putText(frame, f"Shoulder: {shoulder_w:3d}px (dist proxy)",
                    (10, frame_h-28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        mode_str = "LiDAR: UART connected" if state.uart_connected else "LiDAR: not connected"
        mode_col = (0, 255, 0) if state.uart_connected else (80, 80, 80)
        cv2.putText(frame, mode_str, (10, frame_h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, mode_col, 1)

        # ---------------------------------------------------------------
        # Frame cap
        # ---------------------------------------------------------------
        elapsed    = time.time() - loop_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        # ---------------------------------------------------------------
        # Write to shared state
        # ---------------------------------------------------------------
        with state.lock:
            state.person_detected   = detected
            state.person_angle_deg  = person_angle
            state.x_norm            = x_norm
            state.y_norm            = y_norm
            state.x_error_px        = x_err
            state.y_error_px        = y_err
            state.shoulder_width_px = shoulder_w
            state.camera_frame      = frame.copy()

    cap.release()
    print("[Camera] Stopped.")

# =============================================================================
# LiDAR Thread
# Runs sweep + Kalman filter + DBSCAN, writes results to SharedState
# PHASE 2: switch lidar_mode to "uart" and call read_uart_distance()
# =============================================================================

def lidar_thread(state):
    """
    Sweeps pan angle, reads distance (simulated or UART), applies Kalman
    filter, runs DBSCAN clustering. Writes to state: clusters, points,
    current_angle_deg, current_dist_mm, raw_dist_mm, raw_points.
    """
    kalman_filters = [KalmanFilter1D() for _ in range(181)]

    def get_kalman(angle_deg):
        idx = int(round(angle_deg)) + 90
        return kalman_filters[max(0, min(180, idx))]

    current_angle   = float(config.PAN_MIN_DEG)
    sweep_direction = 1
    points          = []
    raw_points      = []
    prev_time       = time.time()
    frame_count     = 0
    last_clusters   = {}

    print("[LiDAR] Started.")

    while state.is_running():
        curr_time = time.time()
        dt        = curr_time - prev_time
        prev_time = curr_time

        # Advance sweep angle
        current_angle += SWEEP_SPEED * sweep_direction * dt
        if current_angle >= PAN_MAX_DEG:
            current_angle   = PAN_MAX_DEG
            sweep_direction = -1
        elif current_angle <= PAN_MIN_DEG:
            current_angle   = PAN_MIN_DEG
            sweep_direction = +1

        # Get distance reading
        # PHASE 2: replace this block with:
        #   raw_dist = read_uart_distance()
        #   if raw_dist is None: continue
        with state.lock:
            mode = state.lidar_mode
        if mode == "simulated":
            raw_dist = simulate_lidar_reading(current_angle)
        else:
            # PHASE 2 placeholder — will call read_uart_distance() here
            raw_dist = simulate_lidar_reading(current_angle)

        # Kalman filter
        filtered_dist = get_kalman(current_angle).update(raw_dist)

        # Store points
        raw_px, raw_py   = polar_to_pixel(current_angle, raw_dist)
        filt_px, filt_py = polar_to_pixel(current_angle, filtered_dist)
        raw_points.append((raw_px, raw_py, raw_dist))
        points.append((filt_px, filt_py, filtered_dist))
        if len(raw_points) > MAX_POINTS:  raw_points.pop(0)
        if len(points)     > MAX_POINTS:  points.pop(0)

        # DBSCAN clustering — only re-run every N frames to save CPU
        # Uses last known clusters between updates (fast enough at 60FPS)
        frame_count += 1
        if frame_count % config.DBSCAN_UPDATE_EVERY == 0:
            last_clusters = run_dbscan(points)
        clusters = last_clusters

        # Write to shared state
        with state.lock:
            state.current_angle_deg = current_angle
            state.current_dist_mm   = filtered_dist
            state.raw_dist_mm       = raw_dist
            state.points            = points.copy()
            state.raw_points        = raw_points.copy()
            state.clusters          = clusters

    print("[LiDAR] Stopped.")

# =============================================================================
# Fusion Thread
# Reads camera + LiDAR state, identifies which cluster is the person,
# renders the radar display with person arc overlay.
# PHASE 3: add send_servo_command(pan, tilt) via UART here
# PHASE 6: add PID loop here to compute servo_pan/tilt_deg
# =============================================================================

def fusion_thread(state):
    """
    Fuses camera angle with LiDAR clusters to identify person cluster.
    Renders the radar window with:
      - All clusters labeled
      - Person cluster highlighted in cyan
      - Camera FOV arc showing where the camera sees the person
      - Fusion HUD showing confirmed person distance
    """
    print("[Fusion] Started.")

    # Initialize PID controllers for pan and tilt axes
    pid_pan  = PIDController(Kp=30.0, Ki=0.5, Kd=5.0)
    pid_tilt = PIDController(Kp=12.0, Ki=0.0, Kd=3.0)

    prev_time = time.time()

    while state.is_running():
        curr_time = time.time()
        fps       = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        # Read shared state snapshot
        with state.lock:
            person_detected  = state.person_detected
            person_angle     = state.person_angle_deg
            current_angle    = state.current_angle_deg
            current_dist     = state.current_dist_mm
            raw_dist         = state.raw_dist_mm
            points           = state.points.copy()
            raw_points       = state.raw_points.copy()
            clusters         = state.clusters.copy()
            uart_connected   = state.uart_connected
            pid_enabled      = state.pid_enabled

        # ---------------------------------------------------------------------
        # Fusion: find which cluster is closest to the person's camera angle
        # Converts person_angle to a pixel position, finds nearest cluster
        # centroid within a tolerance cone
        # ---------------------------------------------------------------------
        person_dist_mm    = None
        person_cluster_id = None

        if person_detected and clusters:
            # -----------------------------------------------------------------
            # Shoulder-width to distance estimation
            # Calibrated for Logitech C270 at 960px wide with ~60deg HFOV
            # Real shoulder width ~450mm average adult
            # dist_mm = (focal_length_px * real_width_mm) / pixel_width
            # focal_length_px ≈ frame_width / (2 * tan(HFOV/2)) ≈ 870px
            # -----------------------------------------------------------------
            FOCAL_LENGTH_PX    = 870.0
            SHOULDER_WIDTH_MM  = 450.0

            with state.lock:
                shoulder_px = state.shoulder_width_px

            if shoulder_px > 10:    # Only estimate if shoulder is visible
                camera_dist_estimate = (FOCAL_LENGTH_PX * SHOULDER_WIDTH_MM) / shoulder_px
            else:
                camera_dist_estimate = None

            # -----------------------------------------------------------------
            # Score each cluster by combined angle + distance error
            # Angle weight and distance weight are normalized independently
            # so neither dominates unfairly
            # -----------------------------------------------------------------
            ANGLE_TOLERANCE    = config.FUSION_ANGLE_TOLERANCE_DEG
            DIST_TOLERANCE     = config.FUSION_DIST_TOLERANCE_MM
            ANGLE_WEIGHT       = 1.0    # How much angle error matters
            DIST_WEIGHT        = 2.0    # How much distance error matters
                                        # Lower = angle is primary, dist is tiebreaker

            best_score = float("inf")

            for label, cluster in clusters.items():
                cx, cy = cluster["centroid"]
                dx     = cx - CENTER_X
                dy     = CENTER_Y - cy

                # Angle of this cluster from sensor origin
                cluster_angle = math.degrees(math.atan2(dx, dy))
                angle_diff    = abs(cluster_angle - person_angle)

                # Skip clusters too far off in angle
                if angle_diff > ANGLE_TOLERANCE:
                    continue

                # Hard distance cutoff — reject clusters way off from camera estimate
                if camera_dist_estimate:
                    if cluster["dist_mm"] > camera_dist_estimate * 5.0:
                        continue
                    if cluster["dist_mm"] < camera_dist_estimate * 0.2:
                        continue

                # Normalized angle score (0=perfect, 1=at tolerance limit)
                angle_score = angle_diff / ANGLE_TOLERANCE

                # Normalized distance score
                if camera_dist_estimate and DIST_TOLERANCE > 0:
                    dist_diff  = abs(cluster["dist_mm"] - camera_dist_estimate)
                    dist_score = min(1.0, dist_diff / DIST_TOLERANCE)
                else:
                    dist_score = 0.0    # No distance info — ignore dist term

                # Combined weighted score — lower is better
                score = ANGLE_WEIGHT * angle_score + DIST_WEIGHT * dist_score

                if score < best_score:
                    best_score        = score
                    person_dist_mm    = cluster["dist_mm"]
                    person_cluster_id = label

        # Write fusion results back to shared state
        with state.lock:
            state.person_dist_mm   = person_dist_mm
            state.person_cluster_id = person_cluster_id

        # ---------------------------------------------------------------------
        # PID Loop (Phase 6)
        # Runs whenever a person is detected
        # Outputs servo angles that will go to FPGA over UART in Phase 3
        # ---------------------------------------------------------------------
        if person_detected:
            pan_cmd  = pid_pan.update(state.x_norm)
            tilt_cmd = 90.0     # Fixed center until hardware — tune tilt with real servos
            with state.lock:
                state.servo_pan_deg     = pan_cmd
                state.servo_tilt_deg    = tilt_cmd
                state.servo_pan_display = pan_cmd
                state.servo_tilt_display = tilt_cmd
        else:
            # No person — reset integral so it doesn't wind up
            pid_pan.reset()
            pid_tilt.reset()
        #     tilt_cmd = pid_tilt.update(state.y_norm)
        #     with state.lock:
        #         state.servo_pan_deg  = pan_cmd
        #         state.servo_tilt_deg = tilt_cmd
        #     # PHASE 3: send_servo_command(pan_cmd, tilt_cmd)

        # ---------------------------------------------------------------------
        # Render radar canvas
        # ---------------------------------------------------------------------
        canvas = np.full((RADAR_H, RADAR_W, 3), COLOR_BG, dtype=np.uint8)
        draw_grid(canvas)

        # Raw points (faint)
        for i, (px, py, dist) in enumerate(raw_points):
            alpha = (i+1) / max(len(raw_points), 1) * 0.25
            faded = tuple(int(c * alpha) for c in COLOR_RAW)
            cv2.circle(canvas, (px, py), 1, faded, -1)

        # Filtered points
        for i, (px, py, dist) in enumerate(points):
            alpha = (i+1) / max(len(points), 1)
            color = point_color(dist)
            faded = tuple(int(c * alpha) for c in color)
            cv2.circle(canvas, (px, py), 2, faded, -1)

        # Draw clusters
        for label, cluster in clusters.items():
            is_person = (label == person_cluster_id)
            color     = COLOR_PERSON_LABEL if is_person else CLUSTER_COLORS[label % len(CLUSTER_COLORS)]
            cx, cy    = cluster["centroid"]
            dist_m    = cluster["dist_mm"] / 1000.0

            # Convex hull
            pts_arr = np.array([(p[0], p[1]) for p in cluster["points"]])
            if len(pts_arr) >= 3:
                hull = cv2.convexHull(pts_arr)
                thickness = 2 if is_person else 1
                cv2.polylines(canvas, [hull], True, color, thickness)

            # Centroid
            cv2.circle(canvas, (cx, cy), 8 if is_person else 6, color, -1)
            cv2.circle(canvas, (cx, cy), 10 if is_person else 8, color, 1)

            # Label
            obj_label = "PERSON" if is_person else f"OBJ {label+1}"
            cv2.putText(canvas, obj_label,       (cx+12, cy-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 if is_person else 0.4, color, 2 if is_person else 1)
            cv2.putText(canvas, f"{dist_m:.2f}m", (cx+12, cy+12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.putText(canvas, f"{cluster['count']}pts", (cx+12, cy+28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

        # Camera FOV arc on radar (shows where camera is looking)
        if person_detected:
            fov_half  = CAMERA_HFOV_DEG / 2.0
            arc_left  = person_angle - fov_half
            arc_right = person_angle + fov_half
            arc_r     = int(MAX_DIST_MM * SCALE)

            # Draw FOV cone edges
            left_end  = polar_to_pixel(arc_left,  MAX_DIST_MM)
            right_end = polar_to_pixel(arc_right, MAX_DIST_MM)
            cv2.line(canvas, (CENTER_X, CENTER_Y), left_end,  COLOR_PERSON_ARC, 1)
            cv2.line(canvas, (CENTER_X, CENTER_Y), right_end, COLOR_PERSON_ARC, 1)

            # Draw arc between the two edges
            # OpenCV ellipse angles: 0=right, measured clockwise
            # We need to map our angle convention to OpenCV's
            start_cv = int(270 + arc_left)
            end_cv   = int(270 + arc_right)
            cv2.ellipse(canvas, (CENTER_X, CENTER_Y),
                        (arc_r, arc_r), 0, start_cv, end_cv,
                        COLOR_PERSON_ARC, 1)

            # Person direction line
            person_end = polar_to_pixel(person_angle, MAX_DIST_MM * 0.9)
            cv2.line(canvas, (CENTER_X, CENTER_Y), person_end,
                     COLOR_PERSON_ARC, 2)

            # If we have a confirmed distance, mark it on the line
            if person_dist_mm:
                mark = polar_to_pixel(person_angle, person_dist_mm)
                cv2.circle(canvas, mark, 10, COLOR_PERSON_ARC, 2)
                cv2.circle(canvas, mark, 4,  COLOR_PERSON_ARC, -1)

        # Sweep line
        sweep_end = polar_to_pixel(current_angle, MAX_DIST_MM)
        cv2.line(canvas, (CENTER_X, CENTER_Y), sweep_end, COLOR_SWEEP, 1)
        cv2.circle(canvas, polar_to_pixel(current_angle, current_dist), 5, COLOR_FILTERED, -1)

        # ---------------------------------------------------------------------
        # HUD Panels
        # ---------------------------------------------------------------------

        # Main metrics (top left)
        draw_panel(canvas, 5, 5, 245, 170)
        cv2.putText(canvas, f"FPS:       {fps:5.1f}",           (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
        cv2.putText(canvas, f"Sweep:     {current_angle:+6.1f} deg", (10,48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
        cv2.putText(canvas, f"Raw dist:  {raw_dist:5.0f} mm",   (10,71),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_RAW,  1)
        cv2.putText(canvas, f"Filt dist: {current_dist:5.0f} mm", (10,94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_FILTERED, 1)
        cv2.putText(canvas, f"Objects:   {len(clusters):2d}",   (10,117),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
        cv2.putText(canvas, f"Points:    {len(points):3d}",     (10,140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)

        mode_col = (0,255,0) if uart_connected else COLOR_WARN
        mode_str = "UART" if uart_connected else "SIMULATED"
        cv2.putText(canvas, f"LiDAR:     {mode_str}",           (10,163),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_col, 1)

        # Fusion panel (top right)
        panel_x = RADAR_W - 220
        draw_panel(canvas, panel_x, 5, 213, 100)
        cv2.putText(canvas, "-- FUSION --", (panel_x+40, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

        if person_detected:
            pa_str = f"{person_angle:+.1f} deg"
            pd_str = f"{person_dist_mm/1000:.2f}m" if person_dist_mm else "no match"
            cv2.putText(canvas, f"Person angle: {pa_str}",  (panel_x+5, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_PERSON_ARC, 1)
            cv2.putText(canvas, f"Person dist:  {pd_str}",  (panel_x+5, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_PERSON_ARC, 1)
            with state.lock:
                pan_disp  = state.servo_pan_display
                tilt_disp = state.servo_tilt_display
            cv2.putText(canvas, f"Pan servo:  {pan_disp:5.1f} deg",
                        (panel_x+5, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,200,255), 1)
            cv2.putText(canvas, f"Tilt servo: {tilt_disp:5.1f} deg",
                        (panel_x+5, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,200,255), 1)
        else:
            cv2.putText(canvas, "No person detected", (panel_x+5, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,180), 1)

        # Cluster list (right side below fusion panel)
        list_y = 115
        draw_panel(canvas, panel_x, list_y, 213, 20 + len(clusters)*20)
        cv2.putText(canvas, "DETECTED OBJECTS", (panel_x+5, list_y+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT, 1)
        for label, cluster in clusters.items():
            is_person = (label == person_cluster_id)
            color     = COLOR_PERSON_LABEL if is_person else CLUSTER_COLORS[label % len(CLUSTER_COLORS)]
            name      = "PERSON" if is_person else f"OBJ {label+1}"
            dist_m    = cluster["dist_mm"] / 1000.0
            y_pos     = list_y + 36 + label*20
            if y_pos < RADAR_H - 20:
                cv2.putText(canvas,
                            f"{name}: {dist_m:.2f}m ({cluster['count']}pts)",
                            (panel_x+5, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

        # Mode badge (bottom center)
        draw_panel(canvas, CENTER_X-80, RADAR_H-30, 160, 24)
        badge = "FPGA CONNECTED" if uart_connected else "MODE: SIMULATED"
        badge_col = (0,255,0) if uart_connected else COLOR_WARN
        cv2.putText(canvas, badge, (CENTER_X-72, RADAR_H-13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_col, 1)

        # Write radar frame to shared state for main thread to display
        with state.lock:
            state.radar_frame = canvas


    print("[Fusion] Stopped.")

# =============================================================================
# Entry Point - Main thread owns ALL OpenCV windows
# On Windows, cv2.imshow and cv2.waitKey MUST run on the main thread.
# Threads only compute and write to SharedState.
# Main thread reads SharedState and renders both windows.
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print(" FPGA LiDAR + CV Tracking System")
    print(" Press Q in any window to quit")
    print("=" * 50)

    state = SharedState()
    logger = TrackingLogger()
    logger.start()
    defense = HomeDefenseMonitor()

    # Start AI analyst
    analyst = AIAnalyst(config.GEMINI_API_KEY) if config.AI_ENABLED else None
    if analyst:
        analyst.start(state)

    # Worker threads — compute only, no OpenCV GUI calls
    t_camera = threading.Thread(target=camera_thread, args=(state,), daemon=True)
    t_lidar  = threading.Thread(target=lidar_thread,  args=(state,), daemon=True)
    t_fusion = threading.Thread(target=fusion_thread,  args=(state,), daemon=True)

    t_camera.start()
    t_lidar.start()
    t_fusion.start()

    windows_positioned = False

    # Main thread render loop
    while state.is_running():
        # Log current state
        logger.update(state)
        # Home defense monitoring
        with state.lock:
            _detected  = state.person_detected
            _cam_frame = state.camera_frame
            _ai_result = analyst.get_result() if analyst else {"alert_level": "NONE"}
        defense_metrics = defense.update(
            _detected, _cam_frame, _ai_result["alert_level"]
        )
        # Read latest frames from shared state
        with state.lock:
            cam_frame  = state.camera_frame
            radar_frame = state.radar_frame

        # Show camera window
        # Draw zone overlays on camera frame
        if cam_frame is not None:
            h, w = cam_frame.shape[:2]

            # Dwell time + zone in bottom right
            with state.lock:
                _x_norm = state.x_norm
                _detected = state.person_detected
            zone = defense.get_zone(_x_norm) if _detected else "CLEAR"
            dwell = defense_metrics["dwell_time"]
            snaps = defense_metrics["dwell_threat"]

            draw_panel(cam_frame, w-210, h-165, 205, 70)
            cv2.putText(cam_frame, f"Dwell: {dwell:.1f}s",
                        (w-205, h-145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1)
            cv2.putText(cam_frame, f"Snapshots: {defense_metrics['snapshots']}",
                        (w-205, h-122),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)
            # Draw AI overlay on camera frame
            if analyst:
                ai = analyst.get_result()
                alert_color = ALERT_COLORS.get(ai["alert_level"], (80, 80, 80))
                ah = cam_frame.shape[0]
                aw = cam_frame.shape[1]

                # Alert banner (bottom of frame)
                draw_panel(cam_frame, 0, ah-90, aw, 90, alpha=0.7)

                # Alert level badge
                cv2.putText(cam_frame, f"[ {ai['alert_level']} ]",
                            (10, ah-65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, alert_color, 2)

                # Behavior
                cv2.putText(cam_frame, f"Behavior: {ai['behavior']}",
                            (10, ah-42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

                # Operator readout
                cv2.putText(cam_frame, ai['operator_readout'],
                            (10, ah-18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, alert_color, 1)

                # Alert level border around entire frame
                border_thickness = 3
                cv2.rectangle(cam_frame,
                              (0, 0),
                              (aw-1, ah-1),
                              alert_color, border_thickness)

            cv2.imshow("LiDAR Tracker - Camera", cam_frame)

        # Show radar window
        if radar_frame is not None:
            cv2.imshow("LiDAR Tracker - Fusion Radar", radar_frame)

        # Position windows once on first successful render
        if not windows_positioned and cam_frame is not None and radar_frame is not None:
            cv2.moveWindow("LiDAR Tracker - Camera",       0,   0)
            cv2.moveWindow("LiDAR Tracker - Fusion Radar", 700, 0)
            windows_positioned = True

        # Single waitKey on main thread handles all windows
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quit received - shutting down...")
            state.stop()
            break

    logger.stop()
    if analyst:
        analyst.stop()
    cv2.destroyAllWindows()
    print("System shut down.")