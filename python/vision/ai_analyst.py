# =============================================================================
# ai_analyst.py
# Real-time AI Scene Analysis using Google Gemini Vision
#
# Upgrades:
#   - Home defense context in system prompt
#   - Threat history passed to Gemini for pattern detection
#   - Structured JSON response with richer fields
#
# Author: Benjamin
# Project: FPGA LiDAR + CV Human Tracking System
# =============================================================================

from google import genai
from google.genai import types
import threading
import time
import json
import cv2
import base64
import config

GEMINI_MODEL = "gemini-2.5-flash"
ANALYSIS_INTERVAL = 10.0
MAX_RETRIES       = 2
HISTORY_LENGTH    = 3       # Number of past results to include for pattern detection

ALERT_COLORS = {
    "LOW":    (0,   255, 0  ),
    "MEDIUM": (0,   165, 255),
    "HIGH":   (0,   0,   255),
    "NONE":   (80,  80,  80 ),
}

ANALYSIS_PROMPT = """
You are an AI security analyst for a residential home defense perimeter monitoring system.
Analyze this camera frame in the context of home security.

Recent threat history (oldest to newest):
{history}

Assess the current frame and return ONLY a JSON object with these exact fields:
{{
  "behavior": "<one short tactical phrase describing subject action>",
  "operator_readout": "<one sentence formal security status report>",
  "alert_level": "<LOW, MEDIUM, or HIGH>",
  "alert_reason": "<one short phrase explaining threat assessment>",
  "movement": "<approaching, retreating, stationary, or unknown>",
  "hands_visible": "<yes, no, or partial>",
  "dwell_note": "<brief note if subject appears to be lingering, else empty string>"
}}

Alert level criteria:
- LOW: neutral posture, passing through, hands visible, non-threatening behavior
- MEDIUM: lingering without clear purpose, partially obscured, approaching slowly,
          suspicious posture, unidentified object, hands not fully visible
- HIGH: aggressive approach, running toward camera, raised object, threatening
        posture, erratic movement, attempting to conceal identity

No person detected response:
{{
  "behavior": "No subject detected",
  "operator_readout": "Perimeter clear. No subjects in view.",
  "alert_level": "NONE",
  "alert_reason": "No person in frame",
  "movement": "unknown",
  "hands_visible": "unknown",
  "dwell_note": ""
}}

Return ONLY the JSON object. No markdown, no backticks, no explanation.
""".strip()


class AIAnalyst:
    def __init__(self, api_key):
        self.client   = genai.Client(api_key=api_key)
        self._running = False
        self._thread  = None
        self._lock    = threading.Lock()
        self._history = []      # List of past result summaries for context

        self.result = {
            "behavior":        "Initializing...",
            "operator_readout": "AI security analyst starting up.",
            "alert_level":     "NONE",
            "alert_reason":    "Starting",
            "movement":        "unknown",
            "hands_visible":   "unknown",
            "dwell_note":      ""
        }

    def start(self, state):
        self._running = True
        self._thread  = threading.Thread(
            target=self._run, args=(state,), daemon=True
        )
        self._thread.start()
        print("[AI] Gemini security analyst started.")

    def stop(self):
        self._running = False
        print("[AI] Gemini analyst stopped.")

    def get_result(self):
        with self._lock:
            return self.result.copy()

    def _build_history_string(self):
        """Formats recent results into a string for Gemini context."""
        if not self._history:
            return "No prior observations."
        lines = []
        for i, h in enumerate(self._history):
            lines.append(
                f"T-{len(self._history)-i}: [{h['alert_level']}] "
                f"{h['behavior']} — {h['movement']} — "
                f"hands: {h['hands_visible']}"
            )
        return "\n".join(lines)

    def _frame_to_base64(self, frame):
        small = cv2.resize(frame, (640, 360))
        _, buffer = cv2.imencode(
            '.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        return base64.b64encode(buffer).decode('utf-8')

    def _analyze_frame(self, frame):
        try:
            b64     = self._frame_to_base64(frame)
            history = self._build_history_string()
            prompt  = ANALYSIS_PROMPT.format(history=history)

            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    prompt,
                    types.Part.from_bytes(
                        data=base64.b64decode(b64),
                        mime_type="image/jpeg"
                    )
                ]
            )

            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            result = json.loads(text)

            # Validate and normalize
            required = ["behavior", "operator_readout", "alert_level",
                        "alert_reason", "movement", "hands_visible", "dwell_note"]
            for field in required:
                if field not in result:
                    result[field] = "unknown"

            result["alert_level"] = result["alert_level"].upper()
            if result["alert_level"] not in ["LOW", "MEDIUM", "HIGH", "NONE"]:
                result["alert_level"] = "LOW"

            return result

        except json.JSONDecodeError:
            print("[AI] JSON parse error")
            return None
        except Exception as e:
            print(f"[AI] API error: {e}")
            return None

    def _run(self, state):
        # Wait for system to fully initialize before first API call
        time.sleep(3.0)
        
        while self._running and state.is_running():
            with state.lock:
                frame = state.camera_frame

            if frame is None:
                time.sleep(0.5)
                continue

            result = None
            for attempt in range(MAX_RETRIES):
                result = self._analyze_frame(frame)
                if result:
                    break
                time.sleep(0.5)

            if result:
                # Update history
                self._history.append({
                    "alert_level":  result["alert_level"],
                    "behavior":     result["behavior"],
                    "movement":     result["movement"],
                    "hands_visible": result["hands_visible"]
                })
                if len(self._history) > HISTORY_LENGTH:
                    self._history.pop(0)

                with self._lock:
                    self.result = result
                print(f"[AI] {result['alert_level']} — {result['behavior']} "
                      f"| {result['movement']} | hands: {result['hands_visible']}")
            else:
                with self._lock:
                    self.result["operator_readout"] = "AI analysis unavailable."

            time.sleep(ANALYSIS_INTERVAL)