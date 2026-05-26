# =============================================================================
# config.py
# Central configuration for FPGA LiDAR + CV Tracking System
#
# All tunable parameters live here. Change values here instead of
# hunting through the codebase. Grouped by subsystem.
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

# =============================================================================
# AI
# =============================================================================
GEMINI_API_KEY    = "AIzaSyBHjsMh-6YRxZiPVsjQtvlpZ56JJTorJ_Q"    # Google AI Studio key
AI_ENABLED        = True

# =============================================================================
# Camera
# =============================================================================
CAMERA_INDEX        = 0         # Webcam index (try 1 or 2 if 0 doesn't work)
CAMERA_W            = 960       # Capture width
CAMERA_H            = 540       # Capture height
CAMERA_FPS_CAP      = 30        # Max frames per second to process
CAMERA_HFOV_DEG     = 60.0      # Logitech C270 horizontal field of view

MEDIAPIPE_DETECTION_CONF  = 0.5 # Min confidence to detect a person
MEDIAPIPE_TRACKING_CONF   = 0.5 # Min confidence to keep tracking

# =============================================================================
# LiDAR / Sweep
# =============================================================================
MAX_DIST_MM         = 4000      # VL53L1X max range
MIN_DIST_MM         = 40        # VL53L1X min range
SWEEP_SPEED_DEG_S   = 60        # Simulated sweep speed (degrees per second)
PAN_MIN_DEG         = -90       # Left limit of pan
PAN_MAX_DEG         =  90       # Right limit of pan
MAX_POINTS          = 400       # Point history size
LIDAR_MODE          = "simulated"  # "simulated" | "uart"
UART_PORT           = "COM3"    # Serial port when FPGA connected (Phase 2)
UART_BAUD           = 115200    # Baud rate (must match FPGA UART module)

# =============================================================================
# Kalman Filter
# =============================================================================
KALMAN_PROCESS_NOISE      = 10.0  # Q: higher = adapts faster to real changes
KALMAN_MEASUREMENT_NOISE  = 80.0  # R: higher = smoother but slower response

# =============================================================================
# DBSCAN Clustering
# =============================================================================
DBSCAN_EPS          = 20        # Max pixel distance between points in cluster
DBSCAN_MIN_SAMPLES  = 8         # Min points to form a cluster
DBSCAN_UPDATE_EVERY = 5         # Only re-run DBSCAN every N frames (CPU saver)

# =============================================================================
# Fusion
# =============================================================================
FUSION_ANGLE_TOLERANCE_DEG = 15.0   # How close cluster angle must be to camera angle
FUSION_DIST_TOLERANCE_MM   = 800.0  # Max difference between shoulder proxy and cluster dist

# =============================================================================
# PID Controllers
# =============================================================================
PID_PAN_KP          = 30.0
PID_PAN_KI          = 0.5
PID_PAN_KD          = 5.0

PID_TILT_KP         = 0.0      # Disabled until hardware arrives
PID_TILT_KI         = 0.0
PID_TILT_KD         = 0.0

PID_DEADZONE        = 0.05     # Normalized error smaller than this = ignore
PID_INTEGRAL_LIMIT  = 30.0     # Anti-windup clamp

SERVO_PAN_MIN       = 0.0
SERVO_PAN_MAX       = 180.0
SERVO_TILT_MIN      = 60.0
SERVO_TILT_MAX      = 120.0

# =============================================================================
# Radar Display
# =============================================================================
RADAR_W             = 800
RADAR_H             = 800
RADAR_SCALE         = 0.09      # Pixels per mm

# =============================================================================
# Logging
# =============================================================================
LOGGING_ENABLED     = True
LOG_FILE            = "assets/tracking_log.csv"
LOG_INTERVAL_SEC    = 0.1       # Log a row every N seconds

# =============================================================================
# Home Defense Settings
# =============================================================================
# Zone boundaries as fractions of frame width (0.0 to 1.0)
# Frame is divided into three zones left to right:
ZONE_SAFE_MAX       = 0.25      # Left 25% = safe zone (person far left)
ZONE_ALERT_MIN      = 0.75      # Right 75% boundary = alert zone (person far right)
# Anything between ZONE_SAFE_MAX and ZONE_ALERT_MIN = warning zone

DWELL_TIME_WARNING  = 10.0      # Seconds before flagging as suspicious
DWELL_TIME_ALERT    = 30.0      # Seconds before HIGH alert from dwell alone

SNAPSHOT_DIR        = "assets/snapshots"    # Where to save alert snapshots
SNAPSHOT_ON_HIGH    = True                  # Save snapshot on HIGH alert

AUDIO_ALERT_ENABLED = False    # Beep on HIGH alert
AUDIO_ALERT_FREQ    = 1000      # Beep frequency in Hz
AUDIO_ALERT_DUR     = 200       # Beep duration in ms

AI_CONTEXT = """
You are an AI security system for a residential home defense perimeter monitor.
Your job is to analyze camera frames and assess potential security threats.
You are monitoring the main entry/approach area of a home.
Treat all unknown persons as potential threats until behavior indicates otherwise.
Be specific, concise, and use security/tactical language.
"""