# =============================================================================
# logger.py
# CSV Data Logger for Tracking System
#
# What this does:
#   - Logs all tracking metrics to a CSV file in real time
#   - Useful for PID tuning analysis, demo writeup, and GitHub documentation
#   - Runs in its own thread so it never blocks the tracking loop
#
# CSV columns:
#   timestamp, person_detected, person_angle_deg, person_dist_mm,
#   x_norm, y_norm, servo_pan_deg, servo_tilt_deg, objects_detected
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

import csv
import time
import os
import threading
import config

class TrackingLogger:
    def __init__(self):
        # Ensure assets directory exists
        os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)

        self.log_file     = config.LOG_FILE
        self.interval     = config.LOG_INTERVAL_SEC
        self.enabled      = config.LOGGING_ENABLED
        self._lock        = threading.Lock()
        self._running     = False
        self._latest_row  = None    # Most recent data snapshot to log
        self._thread      = None

        # CSV column headers
        self.headers = [
            "timestamp",            # Unix time
            "elapsed_sec",          # Seconds since logger started
            "person_detected",      # bool
            "person_angle_deg",     # Camera-derived pan angle
            "person_dist_mm",       # LiDAR-confirmed distance (None if no match)
            "x_norm",               # Normalized horizontal error (-1 to 1)
            "y_norm",               # Normalized vertical error (-1 to 1)
            "servo_pan_deg",        # PID output for pan servo
            "servo_tilt_deg",       # PID output for tilt servo
            "objects_detected",     # Number of DBSCAN clusters
            "lidar_mode",           # "simulated" or "uart"
        ]

    def start(self):
        """Start the logging thread."""
        if not self.enabled:
            print("[Logger] Logging disabled in config.")
            return

        self._running   = True
        self._start_time = time.time()

        # Open CSV file and write header
        self._file   = open(self.log_file, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.headers)
        self._writer.writeheader()
        self._file.flush()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[Logger] Logging to {self.log_file}")

    def update(self, state):
        """
        Call this every frame with the current SharedState.
        Thread-safe — just snapshots the data, actual write happens in logger thread.
        """
        if not self.enabled:
            return

        with state.lock:
            row = {
                "timestamp":        round(time.time(), 3),
                "elapsed_sec":      round(time.time() - self._start_time, 3),
                "person_detected":  int(state.person_detected),
                "person_angle_deg": round(state.person_angle_deg, 2),
                "person_dist_mm":   round(state.person_dist_mm, 1) if state.person_dist_mm else "",
                "x_norm":           round(state.x_norm, 4),
                "y_norm":           round(state.y_norm, 4),
                "servo_pan_deg":    round(state.servo_pan_deg, 2),
                "servo_tilt_deg":   round(state.servo_tilt_deg, 2),
                "objects_detected": len(state.clusters),
                "lidar_mode":       state.lidar_mode,
            }

        with self._lock:
            self._latest_row = row

    def _run(self):
        """Logger thread — writes latest snapshot at configured interval."""
        while self._running:
            time.sleep(self.interval)

            with self._lock:
                row = self._latest_row

            if row is not None:
                self._writer.writerow(row)
                self._file.flush()  # Flush so data isn't lost if program crashes

    def stop(self):
        """Stop logging and close the file cleanly."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if hasattr(self, "_file"):
            self._file.close()
        print(f"[Logger] Saved to {self.log_file}")