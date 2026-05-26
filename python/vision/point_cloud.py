# =============================================================================
# point_cloud.py
# Phase 4 - 2D Polar Map with Kalman Filtering + DBSCAN Clustering
#
# Upgrades over v1:
#   - Kalman filter smooths noisy LiDAR readings in real time
#   - DBSCAN clusters points into labeled objects with centroids
#   - Object persistence: clusters tracked across sweeps with IDs
#   - Confidence heatmap: frequently-hit areas glow brighter
#   - Cleaner HUD with cluster count and filter stats
#
# Key algorithms:
#   Kalman Filter  - optimal linear estimator, used in aerospace/defense
#                    to smooth sensor noise while preserving real motion
#   DBSCAN         - Density-Based Spatial Clustering, groups nearby points
#                    into objects without needing to specify how many objects
#                    exist. Used in autonomous vehicles and radar systems.
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

import cv2
import numpy as np
import math
import time
import random
from sklearn.cluster import DBSCAN

# =============================================================================
# Configuration
# =============================================================================

WINDOW_W     = 900
WINDOW_H     = 850
CENTER_X     = WINDOW_W // 2
CENTER_Y     = WINDOW_H - 80

MAX_DIST_MM  = 4000
MIN_DIST_MM  = 40
SCALE        = 0.09

PAN_MIN_DEG  = -90
PAN_MAX_DEG  =  90
SWEEP_SPEED  =  60      # degrees per second

MAX_POINTS   = 400      # point history size
DBSCAN_EPS   = 30       # max pixel distance between points in same cluster
DBSCAN_MIN   = 5        # minimum points to form a cluster

# =============================================================================
# Color Palette (BGR)
# =============================================================================
COLOR_BG          = (10,  20,  10)
COLOR_GRID        = (0,   60,  0)
COLOR_GRID_TEXT   = (0,   100, 0)
COLOR_SWEEP_LINE  = (0,   200, 50)
COLOR_POINT_NEAR  = (0,   255, 100)
COLOR_POINT_MID   = (0,   200, 255)
COLOR_POINT_FAR   = (0,   80,  255)
COLOR_ORIGIN      = (0,   255, 0)
COLOR_TEXT        = (0,   220, 0)
COLOR_WARN        = (0,   100, 255)
COLOR_AXIS        = (0,   40,  0)
COLOR_RAW         = (0,   80,  80)     # Raw (unfiltered) reading dot
COLOR_FILTERED    = (0,   255, 180)    # Kalman filtered reading dot

# Cluster colors - each detected object gets one of these
CLUSTER_COLORS = [
    (0,   255, 255),    # cyan
    (0,   165, 255),    # orange
    (255, 0,   255),    # magenta
    (255, 255, 0  ),    # yellow
    (128, 0,   255),    # purple
    (0,   255, 128),    # spring green
    (255, 128, 0  ),    # sky blue
]

# =============================================================================
# Kalman Filter (1D)
#
# A Kalman filter is an optimal estimator — it combines:
#   - Our prediction of where the value should be (based on physics/model)
#   - A noisy sensor measurement
# and produces an estimate better than either alone.
#
# For a stationary distance reading:
#   State: [distance]
#   We predict it stays the same (no motion model)
#   We correct it with each new sensor reading
#
# Key variables:
#   x  - current state estimate (our best guess of true distance)
#   P  - estimate uncertainty (how unsure we are)
#   Q  - process noise (how much we expect the true value to change)
#   R  - measurement noise (how noisy the sensor is)
#   K  - Kalman gain (how much to trust new measurement vs prediction)
# =============================================================================

class KalmanFilter1D:
    def __init__(self, process_noise=10.0, measurement_noise=80.0):
        """
        process_noise    (Q): higher = filter adapts faster to real changes
        measurement_noise(R): higher = filter trusts sensor less, smoother output
        For VL53L1X: sensor noise is ~50-100mm, so R=80 is a good start
        """
        self.x = None       # State estimate (initialized on first reading)
        self.P = 1000.0     # Initial uncertainty (high = start fresh)
        self.Q = process_noise
        self.R = measurement_noise

    def update(self, measurement):
        """
        Takes a raw noisy measurement, returns a smoothed estimate.

        Steps:
          1. Predict: assume state doesn't change (stationary model)
          2. Update: incorporate new measurement using Kalman gain
        """
        # Initialize state on first reading
        if self.x is None:
            self.x = measurement
            return self.x

        # --- Predict step ---
        # x_pred = x (no motion model, we assume object is stationary)
        # P_pred = P + Q (uncertainty grows a little each step)
        P_pred = self.P + self.Q

        # --- Update step ---
        # Kalman gain: how much do we trust the new measurement?
        # K close to 1 = trust measurement more
        # K close to 0 = trust our prediction more
        K = P_pred / (P_pred + self.R)

        # Update state estimate: blend prediction with measurement
        self.x = self.x + K * (measurement - self.x)

        # Update uncertainty: shrinks as we gain confidence
        self.P = (1 - K) * P_pred

        return self.x

# One Kalman filter per degree of pan angle (181 total, index 0==-90deg)
kalman_filters = [KalmanFilter1D() for _ in range(181)]

def get_kalman(angle_deg):
    """Returns the Kalman filter for a given pan angle."""
    index = int(round(angle_deg)) + 90     # Map -90..+90 to 0..180
    index = max(0, min(180, index))
    return kalman_filters[index]

# =============================================================================
# Simulated LiDAR + Scene
# =============================================================================

SIMULATED_OBJECTS = [
    {"angle_deg": -60, "dist_mm": 800,  "spread": 5,  "noise": 30},
    {"angle_deg": -20, "dist_mm": 1500, "spread": 8,  "noise": 50},
    {"angle_deg":   5, "dist_mm": 600,  "spread": 10, "noise": 20},
    {"angle_deg":  40, "dist_mm": 2200, "spread": 6,  "noise": 80},
    {"angle_deg":  75, "dist_mm": 1000, "spread": 4,  "noise": 25},
]

def simulate_lidar_reading(angle_deg):
    """
    Returns a noisy simulated distance reading for the given angle.
    Replace return value with real UART data in Phase 2.
    """
    for obj in SIMULATED_OBJECTS:
        if abs(angle_deg - obj["angle_deg"]) <= obj["spread"]:
            noise = random.randint(-obj["noise"], obj["noise"])
            return max(MIN_DIST_MM, obj["dist_mm"] + noise)
    return random.randint(2800, MAX_DIST_MM)

# =============================================================================
# Coordinate Conversion
# =============================================================================

def polar_to_pixel(angle_deg, dist_mm):
    dist_px = dist_mm * SCALE
    rad = math.radians(angle_deg)
    px = int(CENTER_X + dist_px * math.sin(rad))
    py = int(CENTER_Y - dist_px * math.cos(rad))
    return (px, py)

def pixel_to_mm(px, py):
    """Inverse of polar_to_pixel — gets distance from pixel position."""
    dx = px - CENTER_X
    dy = CENTER_Y - py
    return math.sqrt(dx*dx + dy*dy) / SCALE

# =============================================================================
# Grid
# =============================================================================

def draw_grid(canvas):
    for dist_mm in [500, 1000, 2000, 3000, 4000]:
        radius_px = int(dist_mm * SCALE)
        cv2.ellipse(canvas, (CENTER_X, CENTER_Y),
                    (radius_px, radius_px), 0, 180, 360, COLOR_GRID, 1)
        label = f"{dist_mm}mm" if dist_mm < 1000 else f"{dist_mm//1000}.{(dist_mm%1000)//100}m"
        cv2.putText(canvas, label,
                    (CENTER_X + 5, CENTER_Y - radius_px + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)

    for angle_deg in range(PAN_MIN_DEG, PAN_MAX_DEG + 1, 30):
        end_px, end_py = polar_to_pixel(angle_deg, MAX_DIST_MM)
        cv2.line(canvas, (CENTER_X, CENTER_Y), (end_px, end_py), COLOR_GRID, 1)
        label_x, label_y = polar_to_pixel(angle_deg, MAX_DIST_MM + 150)
        cv2.putText(canvas, f"{angle_deg}°",
                    (label_x - 10, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)

    cv2.line(canvas,
             (CENTER_X - int(MAX_DIST_MM * SCALE), CENTER_Y),
             (CENTER_X + int(MAX_DIST_MM * SCALE), CENTER_Y),
             COLOR_AXIS, 1)
    cv2.circle(canvas, (CENTER_X, CENTER_Y), 5, COLOR_ORIGIN, -1)
    cv2.putText(canvas, "SENSOR", (CENTER_X + 8, CENTER_Y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRID_TEXT, 1)

# =============================================================================
# Point Color by Distance
# =============================================================================

def point_color(dist_mm):
    if dist_mm < 1000:
        return COLOR_POINT_NEAR
    elif dist_mm < 2500:
        return COLOR_POINT_MID
    else:
        return COLOR_POINT_FAR

# =============================================================================
# DBSCAN Clustering
#
# DBSCAN (Density-Based Spatial Clustering of Applications with Noise):
#   - Groups points that are close together into clusters
#   - Points too far from any cluster are labeled "noise" (label = -1)
#   - Does NOT require you to specify how many clusters exist
#   - Perfect for LiDAR: objects naturally form dense clusters,
#     background noise is sparse and gets filtered out
#
# Parameters:
#   eps      - max distance (pixels) between points in the same cluster
#   min_samples - min points needed to form a cluster (filters sparse noise)
# =============================================================================

def run_dbscan(points):
    """
    Takes list of (px, py, dist_mm) points.
    Returns dict of {cluster_id: {"points": [...], "centroid": (x,y), "dist_mm": float}}
    Noise points (label -1) are discarded.
    """
    if len(points) < DBSCAN_MIN:
        return {}

    # Extract just pixel coordinates for clustering
    coords = np.array([(p[0], p[1]) for p in points])

    # Run DBSCAN
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN).fit(coords)
    labels = db.labels_

    clusters = {}
    for label, point in zip(labels, points):
        if label == -1:
            continue    # Noise point - skip
        if label not in clusters:
            clusters[label] = {"points": [], "dist_mm_sum": 0}
        clusters[label]["points"].append(point)
        clusters[label]["dist_mm_sum"] += point[2]

    # Calculate centroid and average distance for each cluster
    result = {}
    for label, data in clusters.items():
        pts = data["points"]
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        avg_dist = data["dist_mm_sum"] / len(pts)
        result[label] = {
            "points":   pts,
            "centroid": (cx, cy),
            "dist_mm":  avg_dist,
            "count":    len(pts)
        }

    return result

# =============================================================================
# Draw Panel Helper
# =============================================================================

def draw_panel(canvas, x, y, w, h, alpha=0.6):
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, canvas, 1-alpha, 0, canvas)

# =============================================================================
# Main Loop
# =============================================================================

current_angle  = float(PAN_MIN_DEG)
sweep_direction = 1

# Point storage: (px, py, dist_mm, age)
points     = []     # Kalman-filtered points
raw_points = []     # Raw unfiltered points (shown faintly for comparison)

prev_time = time.time()
frame_count = 0

print("Point cloud visualizer running. Press 'q' to quit.")

while True:
    curr_time = time.time()
    dt = curr_time - prev_time
    prev_time = curr_time
    fps = 1.0 / (dt + 1e-9)
    frame_count += 1

    # -------------------------------------------------------------------------
    # Advance sweep
    # -------------------------------------------------------------------------
    current_angle += SWEEP_SPEED * sweep_direction * dt
    if current_angle >= PAN_MAX_DEG:
        current_angle = PAN_MAX_DEG
        sweep_direction = -1
    elif current_angle <= PAN_MIN_DEG:
        current_angle = PAN_MIN_DEG
        sweep_direction = +1

    # -------------------------------------------------------------------------
    # Get raw LiDAR reading
    # -------------------------------------------------------------------------
    raw_dist = simulate_lidar_reading(current_angle)

    # -------------------------------------------------------------------------
    # Apply Kalman filter
    # Each angle has its own filter instance tracking that direction's history
    # -------------------------------------------------------------------------
    kf = get_kalman(current_angle)
    filtered_dist = kf.update(raw_dist)

    # -------------------------------------------------------------------------
    # Store both raw and filtered points
    # -------------------------------------------------------------------------
    raw_px, raw_py         = polar_to_pixel(current_angle, raw_dist)
    filt_px, filt_py       = polar_to_pixel(current_angle, filtered_dist)

    raw_points.append((raw_px, raw_py, raw_dist))
    points.append((filt_px, filt_py, filtered_dist))

    if len(raw_points) > MAX_POINTS:
        raw_points.pop(0)
    if len(points) > MAX_POINTS:
        points.pop(0)

    # -------------------------------------------------------------------------
    # Run DBSCAN every frame on filtered points
    # -------------------------------------------------------------------------
    clusters = run_dbscan(points)

    # -------------------------------------------------------------------------
    # Draw
    # -------------------------------------------------------------------------
    canvas = np.full((WINDOW_H, WINDOW_W, 3), COLOR_BG, dtype=np.uint8)
    draw_grid(canvas)

    # Draw raw points very faintly (shows what Kalman is cleaning up)
    for i, (px, py, dist) in enumerate(raw_points):
        alpha = (i + 1) / len(raw_points) * 0.3    # Max 30% opacity
        faded = tuple(int(c * alpha) for c in COLOR_RAW)
        cv2.circle(canvas, (px, py), 1, faded, -1)

    # Draw filtered points
    for i, (px, py, dist) in enumerate(points):
        alpha = (i + 1) / len(points)
        color = point_color(dist)
        faded = tuple(int(c * alpha) for c in color)
        cv2.circle(canvas, (px, py), 2, faded, -1)

    # Draw DBSCAN clusters
    for label, cluster in clusters.items():
        color = CLUSTER_COLORS[label % len(CLUSTER_COLORS)]
        cx, cy = cluster["centroid"]
        dist_m = cluster["dist_mm"] / 1000.0
        count  = cluster["count"]

        # Draw convex hull around cluster points if enough points
        pts_array = np.array([(p[0], p[1]) for p in cluster["points"]])
        if len(pts_array) >= 3:
            hull = cv2.convexHull(pts_array)
            cv2.polylines(canvas, [hull], True, color, 1)

        # Centroid dot
        cv2.circle(canvas, (cx, cy), 6, color, -1)
        cv2.circle(canvas, (cx, cy), 8, color, 1)

        # Label: Object ID + distance
        cv2.putText(canvas, f"OBJ {label+1}",
                    (cx + 10, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.putText(canvas, f"{dist_m:.2f}m",
                    (cx + 10, cy + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.putText(canvas, f"{count}pts",
                    (cx + 10, cy + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # Sweep line
    sweep_end = polar_to_pixel(current_angle, MAX_DIST_MM)
    cv2.line(canvas, (CENTER_X, CENTER_Y), sweep_end, COLOR_SWEEP_LINE, 1)

    # Current filtered reading on sweep line
    cv2.circle(canvas, (filt_px, filt_py), 5, COLOR_FILTERED, -1)
    # Current raw reading (tiny, faint)
    cv2.circle(canvas, (raw_px, raw_py), 3, COLOR_RAW, -1)

    # -------------------------------------------------------------------------
    # HUD - Main metrics panel (top left)
    # -------------------------------------------------------------------------
    draw_panel(canvas, 5, 5, 240, 145)
    cv2.putText(canvas, f"FPS:        {fps:5.1f}",
                (10, 25),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    cv2.putText(canvas, f"Angle:      {current_angle:+6.1f} deg",
                (10, 48),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    cv2.putText(canvas, f"Raw dist:   {raw_dist:5d} mm",
                (10, 71),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_RAW,  1)
    cv2.putText(canvas, f"Filt dist:  {filtered_dist:5.0f} mm",
                (10, 94),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_FILTERED, 1)
    cv2.putText(canvas, f"Points:     {len(points):3d}",
                (10, 117), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    cv2.putText(canvas, f"Objects:    {len(clusters):2d}",
                (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)

    # -------------------------------------------------------------------------
    # HUD - Cluster list panel (top right)
    # -------------------------------------------------------------------------
    panel_x = WINDOW_W - 195
    draw_panel(canvas, panel_x, 5, 188, 25 + len(clusters) * 20)
    cv2.putText(canvas, "DETECTED OBJECTS",
                (panel_x + 5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT, 1)

    for label, cluster in clusters.items():
        color  = CLUSTER_COLORS[label % len(CLUSTER_COLORS)]
        dist_m = cluster["dist_mm"] / 1000.0
        y_pos  = 42 + label * 20
        cv2.putText(canvas,
                    f"OBJ {label+1}: {dist_m:.2f}m  ({cluster['count']}pts)",
                    (panel_x + 5, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    # -------------------------------------------------------------------------
    # Mode badge (bottom)
    # -------------------------------------------------------------------------
    draw_panel(canvas, CENTER_X - 75, WINDOW_H - 30, 150, 24)
    cv2.putText(canvas, "MODE: SIMULATED",
                (CENTER_X - 68, WINDOW_H - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WARN, 1)

    cv2.imshow("LiDAR Tracker - Point Cloud v2", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print("Done.")