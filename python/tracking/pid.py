# =============================================================================
# pid.py
# PID Controller for Pan-Tilt Servo Tracking
#
# What this does:
#   - Takes a normalized error value (-1.0 to 1.0) from the camera
#   - Computes a servo correction using proportional, integral, derivative terms
#   - Outputs a servo angle in degrees (0-180, 90=center)
#
# Tuning guide (do this once servos are physically connected):
#   Start with Ki=0, Kd=0, tune Kp until it tracks but oscillates
#   Add Kd to dampen the oscillation
#   Add small Ki only if there's a steady-state offset that won't go away
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

import time

class PIDController:
    def __init__(self,
                 Kp=30.0,           # Proportional gain
                 Ki=0.5,            # Integral gain
                 Kd=5.0,            # Derivative gain
                 output_min=0.0,    # Minimum servo angle (degrees)
                 output_max=180.0,  # Maximum servo angle (degrees)
                 integral_limit=30.0): # Anti-windup clamp on integral term
        """
        Kp  - how aggressively to correct current error
              too high = oscillates, too low = sluggish tracking
        Ki  - corrects lingering steady-state error over time
              too high = slow oscillation and wind-up
        Kd  - dampens rapid changes, acts as a brake
              too high = jittery, too low = overshoots
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.output_min    = output_min
        self.output_max    = output_max
        self.integral_limit = integral_limit

        # Internal state
        self.integral      = 0.0   # Accumulated error over time
        self.prev_error    = 0.0   # Error from last update (for derivative)
        self.prev_time     = None  # Timestamp of last update
        self.output        = 90.0  # Start centered

    def reset(self):
        """
        Resets PID state. Call this when tracking is lost so the
        integral doesn't wind up while no person is detected.
        """
        self.integral   = 0.0
        self.prev_error = 0.0
        self.prev_time  = None
        self.output     = 90.0

    def update(self, error):
        """
        Takes normalized error (-1.0 to 1.0) and returns servo angle (degrees).

        Args:
            error: float, normalized distance from center
                   -1.0 = person at far left
                    0.0 = person centered (no correction needed)
                   +1.0 = person at far right

        Returns:
            float: servo angle in degrees (0.0 to 180.0)
        """
        curr_time = time.time()

        # On first call, initialize timing and return center
        if self.prev_time is None:
            self.prev_time  = curr_time
            self.prev_error = error
            return self.output

        # Time delta — makes PID behavior independent of loop speed
        dt = curr_time - self.prev_time
        if dt <= 0:
            return self.output
        self.prev_time = curr_time

        # Deadzone — ignore tiny errors to prevent constant micro-correction
        # If error is within 5% of center, treat it as zero
        DEADZONE = 0.05
        if abs(error) < DEADZONE:
            error = 0.0

        # -----------------------------------------------------------------
        # Proportional term
        # Direct correction proportional to current error
        # Large error -> large correction
        # -----------------------------------------------------------------
        P = self.Kp * error

        # -----------------------------------------------------------------
        # Integral term
        # Accumulates error over time to fix steady-state offset
        # Anti-windup: clamp integral so it can't grow unbounded
        # Without this, if the person stands at the edge for a long time
        # the integral explodes and the servo slams to its limit
        # -----------------------------------------------------------------
        self.integral += error * dt
        self.integral  = max(-self.integral_limit,
                             min(self.integral_limit, self.integral))
        I = self.Ki * self.integral

        # -----------------------------------------------------------------
        # Derivative term
        # Rate of change of error — acts as a brake
        # If error is shrinking fast, reduce correction to avoid overshoot
        # -----------------------------------------------------------------
        D = self.Kd * (error - self.prev_error) / dt
        self.prev_error = error

        # -----------------------------------------------------------------
        # Combined PID output
        # Convert to servo angle: center (90deg) + correction
        # Positive error (person right of center) -> increase pan angle
        # Negative error (person left of center)  -> decrease pan angle
        # -----------------------------------------------------------------
        correction    = P + I + D
        self.output   = 90.0 + correction

        # Clamp to valid servo range
        pid_tilt = PIDController(Kp=0.0, Ki=0.0, Kd=0.0)  # Disabled until hardware arrives

        return self.output

    def get_terms(self):
        """
        Returns individual P, I, D contributions for debugging/display.
        Call after update() to see what each term is contributing.
        """
        P = self.Kp * self.prev_error
        I = self.Ki * self.integral
        D = 0.0     # D requires dt, shown as 0 here for display purposes
        return P, I, D