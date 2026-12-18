"""
blink_detector.py - Edge-triggered Blink State Machine with smoothing, hysteresis,
face-loss grace window, and fast in-memory EAR baseline calibration.
"""

from __future__ import annotations

from collections import deque
import math
import os
import time
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarkerOptions
import numpy as np

from src.config import (
    BLINK_CALIBRATION_SECONDS,
    BLINK_CLOSE_RATIO,
    BLINK_COOLDOWN_S,
    BLINK_EAR_SMOOTH_WINDOW,
    BLINK_INTENTIONAL_MIN_S,
    BLINK_LONG_SPEAK_S,
    BLINK_MIN_NATURAL_S,
    BLINK_OPEN_RATIO,
)
from src.logger import get_logger

logger = get_logger("blink_detector")


class BlinkDetector:
    """Detects intentional and long blinks using a strict edge-triggered FSM."""

    # Standard 6-point EAR landmark indices (MediaPipe 468-landmark face mesh)
    LEFT_EYE = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE = (362, 385, 387, 263, 373, 380)

    # Finite-state machine states
    STATE_OPEN = "OPEN"
    STATE_CLOSING = "CLOSING"
    STATE_TRIGGERED = "TRIGGERED"
    STATE_WAIT_FOR_OPEN = "WAIT_FOR_OPEN"
    STATE_COOLDOWN = "COOLDOWN"

    # Default thresholds (fallback if calibration has too few face samples)
    DEFAULT_OPEN_BASELINE = 0.27
    DEFAULT_CLOSE_THRESHOLD = 0.19
    DEFAULT_OPEN_THRESHOLD = 0.23

    # Brief face-loss grace period (prevents 1-2 dropped frames from cancelling a blink)
    FACE_LOSS_GRACE_S = 0.25

    def __init__(self, create_landmarker: bool = True) -> None:
        self._landmarker = None
        if create_landmarker:
            base_opts = mp_python.BaseOptions(model_asset_path=self._model_path())
            opts = FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.VIDEO,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

        self._last_ts_ms = 0

        # In-memory calibration & hysteresis thresholds
        self.open_baseline = self.DEFAULT_OPEN_BASELINE
        self.close_threshold = self.DEFAULT_CLOSE_THRESHOLD
        self.open_threshold = self.DEFAULT_OPEN_THRESHOLD
        self.ear_threshold = self.close_threshold
        self.calibrated = False

        # EAR smoothing buffer (in-memory only)
        self._ear_history: deque[float] = deque(maxlen=BLINK_EAR_SMOOTH_WINDOW)

        # Edge-triggered FSM state
        self.state = self.STATE_OPEN
        self._closed_start: Optional[float] = None
        self._cooldown_until: float = 0.0
        self._triggered_action: Optional[str] = None
        self._wait_reopen_after_trigger = False
        self._face_lost_since: Optional[float] = None

        self.total_blinks = 0
        logger.info("BlinkDetector initialized (FSM + hysteresis + MediaPipe VIDEO mode).")

    @staticmethod
    def _model_path() -> str:
        here = os.path.dirname(__file__)
        return os.path.join(here, "face_landmarker.task")

    def _next_timestamp_ms(self) -> int:
        ts_ms = time.monotonic_ns() // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    @staticmethod
    def _ear(landmarks, indices) -> float:
        p0, p1, p2, p3, p4, p5 = (landmarks[i] for i in indices)
        p2_p6 = math.hypot(p1.x - p5.x, p1.y - p5.y)
        p3_p5 = math.hypot(p2.x - p4.x, p2.y - p4.y)
        p1_p4 = math.hypot(p0.x - p3.x, p0.y - p3.y)
        return (p2_p6 + p3_p5) / (2.0 * p1_p4 + 1e-6)

    @staticmethod
    def _pick_primary_face(face_landmarks_list):
        """Select the largest face if multiple faces are present."""
        if len(face_landmarks_list) == 1:
            return face_landmarks_list[0]
        best = face_landmarks_list[0]
        best_span = -1.0
        for lm in face_landmarks_list:
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            span = (max(xs) - min(xs)) + (max(ys) - min(ys))
            if span > best_span:
                best_span = span
                best = lm
        return best

    def _prepare_mp_image(self, frame, frame_rgb=None) -> mp.Image:
        """Prepare contiguous RGB mp.Image, reusing pre-converted RGB when supplied."""
        src_rgb = frame_rgb if frame_rgb is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = src_rgb.shape[:2]
        if w > 640:
            scale = 640.0 / w
            proc = cv2.resize(src_rgb, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            proc = src_rgb
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=proc)

    def get_ear(self, frame, frame_rgb=None) -> Optional[float]:
        """Return raw avg EAR for current frame, or None if no face detected."""
        if self._landmarker is None:
            return None
        try:
            mp_img = self._prepare_mp_image(frame, frame_rgb=frame_rgb)
            detection = self._landmarker.detect_for_video(mp_img, self._next_timestamp_ms())
        except Exception as exc:
            logger.warning(f"FaceLandmarker get_ear error: {exc}")
            return None
        if not detection.face_landmarks:
            return None
        lm = self._pick_primary_face(detection.face_landmarks)
        return (self._ear(lm, self.LEFT_EYE) + self._ear(lm, self.RIGHT_EYE)) / 2.0

    def reset_state(self) -> None:
        """Reset FSM timers and smoothing buffer (e.g., on mode switch or prolonged face loss)."""
        self._ear_history.clear()
        self.state = self.STATE_OPEN
        self._closed_start = None
        self._cooldown_until = 0.0
        self._triggered_action = None
        self._wait_reopen_after_trigger = False
        self._face_lost_since = None

    def set_thresholds_from_baseline(self, baseline_ear: float) -> None:
        """Compute hysteresis close/open thresholds from open-eye baseline in RAM."""
        clamped_base = float(np.clip(baseline_ear, 0.14, 0.42))
        close_thr = round(float(np.clip(clamped_base * BLINK_CLOSE_RATIO, 0.11, 0.30)), 4)
        open_thr = round(max(clamped_base * BLINK_OPEN_RATIO, close_thr + 0.025), 4)

        self.open_baseline = round(clamped_base, 4)
        self.close_threshold = close_thr
        self.open_threshold = open_thr
        self.ear_threshold = close_thr
        self.calibrated = True

    def calibrate(self, cap, duration: float = BLINK_CALIBRATION_SECONDS, render_fn=None) -> float:
        """
        Fast (~1.2s) in-memory open-eye EAR baseline calibration.
        Uses upper-quartile trimming so an accidental quick blink does not skew baseline.
        """
        self.reset_state()
        samples: list[float] = []
        start = time.monotonic()
        logger.info(f"Measuring natural open eyes for {duration:.1f}s...")

        while (elapsed := time.monotonic() - start) < duration:
            if hasattr(cap, "read_latest"):
                latest = cap.read_latest()
                ret, frame, frame_rgb = latest[0], latest[1], latest[2]
            else:
                ret, frame = cap.read()
                frame_rgb = None

            if not ret or frame is None:
                time.sleep(0.01)
                continue

            ear = self.get_ear(frame, frame_rgb=frame_rgb)
            if ear is not None and 0.08 < ear < 0.55:
                samples.append(ear)

            remaining = max(0.0, duration - elapsed)
            progress = min(elapsed / duration, 1.0)

            if render_fn is not None:
                render_fn(frame, remaining, progress, ear, len(samples))
            else:
                cv2.imshow("Silent Eyes", frame)
                cv2.waitKey(1)

        if len(samples) < 8:
            self.open_baseline = self.DEFAULT_OPEN_BASELINE
            self.close_threshold = self.DEFAULT_CLOSE_THRESHOLD
            self.open_threshold = self.DEFAULT_OPEN_THRESHOLD
            self.ear_threshold = self.close_threshold
            self.calibrated = False
            logger.warning(
                f"Calibration had too few face samples ({len(samples)}); "
                f"using fallback close={self.close_threshold:.3f}, open={self.open_threshold:.3f}"
            )
        else:
            sorted_samples = sorted(samples)
            trim_idx = int(len(sorted_samples) * 0.30)
            open_samples = sorted_samples[trim_idx:]
            baseline = float(np.median(open_samples))
            self.set_thresholds_from_baseline(baseline)
            logger.info(
                f"Calibration complete: Open EAR={self.open_baseline:.3f} -> "
                f"close={self.close_threshold:.3f}, open={self.open_threshold:.3f}"
            )

        self.reset_state()
        return self.close_threshold

    def process_ear(
        self,
        raw_ear: Optional[float],
        now: Optional[float] = None,
        left_ear: float = 0.0,
        right_ear: float = 0.0,
    ) -> dict:
        """
        Advance the edge-triggered blink FSM using one EAR observation.
        Separated from MediaPipe inference so timing & state transitions can be
        unit-tested deterministically without a webcam.
        """
        t = time.monotonic() if now is None else float(now)

        result = {
            "face_detected": False,
            "blink_detected": False,       # True once when intentional or long blink fires
            "action": None,                # "next" | "speak" | None
            "is_intentional": False,       # True once for advance ("next")
            "is_long_blink": False,        # True once for select/speak ("speak")
            "is_quick_blink": False,       # True once for natural quick blink (< intentional min)
            "left_ear": float(left_ear),
            "right_ear": float(right_ear),
            "raw_ear": 0.0,
            "avg_ear": 0.0,
            "ear_threshold": self.close_threshold,
            "close_threshold": self.close_threshold,
            "open_threshold": self.open_threshold,
            "closed_duration": 0.0,
            "hold_progress": 0.0,
            "speak_progress": 0.0,
            "cooldown_remaining": 0.0,
            "state": self.state,
            "total_blinks": self.total_blinks,
            "eyes_open": True,
        }

        if raw_ear is None:
            if self._face_lost_since is None:
                self._face_lost_since = t
            elif (t - self._face_lost_since) >= self.FACE_LOSS_GRACE_S:
                self.reset_state()
            result["state"] = self.state
            return result

        self._face_lost_since = None
        result["face_detected"] = True
        result["raw_ear"] = float(raw_ear)
        self._ear_history.append(float(raw_ear))
        smoothed_ear = float(sum(self._ear_history) / len(self._ear_history))
        result["avg_ear"] = smoothed_ear

        # Advance 1-frame TRIGGERED latch into WAIT_FOR_OPEN or COOLDOWN before processing
        if self.state == self.STATE_TRIGGERED:
            if self._wait_reopen_after_trigger and smoothed_ear < self.open_threshold:
                self.state = self.STATE_WAIT_FOR_OPEN
            else:
                self._closed_start = None
                self._cooldown_until = t + BLINK_COOLDOWN_S
                self.state = self.STATE_COOLDOWN

        # Run finite-state machine
        if self.state == self.STATE_OPEN:
            if smoothed_ear < self.close_threshold:
                self.state = self.STATE_CLOSING
                self._closed_start = t
                self._triggered_action = None

        elif self.state == self.STATE_CLOSING:
            duration = max(0.0, t - (self._closed_start or t))
            result["closed_duration"] = duration
            result["hold_progress"] = min(duration / BLINK_INTENTIONAL_MIN_S, 1.0)
            result["speak_progress"] = min(duration / BLINK_LONG_SPEAK_S, 1.0)

            if smoothed_ear >= self.open_threshold:
                if duration >= BLINK_INTENTIONAL_MIN_S:
                    # Intentional blink (~0.48s - 1.19s) -> advance once
                    self.state = self.STATE_TRIGGERED
                    self._triggered_action = "next"
                    self._wait_reopen_after_trigger = False
                    self._closed_start = None
                    self.total_blinks += 1
                    result["blink_detected"] = True
                    result["action"] = "next"
                    result["is_intentional"] = True
                elif duration >= BLINK_MIN_NATURAL_S:
                    # Quick natural blink (ignored for navigation; tracked for emergency)
                    self.state = self.STATE_OPEN
                    self._closed_start = None
                    self.total_blinks += 1
                    result["is_quick_blink"] = True
                else:
                    # Sub-60ms micro-jitter
                    self.state = self.STATE_OPEN
                    self._closed_start = None

            elif duration >= BLINK_LONG_SPEAK_S:
                # Long hold (>=1.20s) -> latch and fire SPEAK once while eyes are closed
                self.state = self.STATE_TRIGGERED
                self._triggered_action = "speak"
                self._wait_reopen_after_trigger = True
                self.total_blinks += 1
                result["blink_detected"] = True
                result["action"] = "speak"
                result["is_long_blink"] = True

        elif self.state == self.STATE_WAIT_FOR_OPEN:
            if self._closed_start is not None:
                result["closed_duration"] = max(0.0, t - self._closed_start)
            result["hold_progress"] = 1.0
            result["speak_progress"] = 1.0
            if smoothed_ear >= self.open_threshold:
                self._closed_start = None
                self._wait_reopen_after_trigger = False
                self._cooldown_until = t + BLINK_COOLDOWN_S
                self.state = self.STATE_COOLDOWN

        elif self.state == self.STATE_COOLDOWN:
            remaining = max(0.0, self._cooldown_until - t)
            result["cooldown_remaining"] = remaining
            if remaining <= 0.0 and smoothed_ear >= self.open_threshold:
                self.state = self.STATE_OPEN
                self._triggered_action = None

        result["state"] = self.state
        result["eyes_open"] = self.state in (self.STATE_OPEN, self.STATE_COOLDOWN) and (
            smoothed_ear >= self.close_threshold
        )
        result["total_blinks"] = self.total_blinks
        return result

    def detect_blink(self, frame, frame_rgb=None, now: Optional[float] = None) -> dict:
        """Process one camera frame and step the blink finite-state machine."""
        if self._landmarker is None:
            return self.process_ear(None, now=now)

        try:
            mp_img = self._prepare_mp_image(frame, frame_rgb=frame_rgb)
            detection = self._landmarker.detect_for_video(mp_img, self._next_timestamp_ms())
        except Exception as exc:
            logger.warning(f"FaceLandmarker detect_for_video error: {exc}")
            return self.process_ear(None, now=now)

        if not detection.face_landmarks:
            return self.process_ear(None, now=now)

        lm = self._pick_primary_face(detection.face_landmarks)
        left_ear = self._ear(lm, self.LEFT_EYE)
        right_ear = self._ear(lm, self.RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2.0
        return self.process_ear(avg_ear, now=now, left_ear=left_ear, right_ear=right_ear)

    def release(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception as exc:
                logger.warning(f"Error closing FaceLandmarker: {exc}")
            self._landmarker = None
        logger.info("BlinkDetector released.")
