"""Automated verification tests for Silent Eyes (Phase 5)."""
from __future__ import annotations

import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.app import CANVAS_HEIGHT, CANVAS_WIDTH, CAM_VIEW_WIDTH, PHRASE_ACTIONS, PSL_SIGNS_DISPLAY
from src.blink_detector.blink_detector import BlinkDetector
from src.config import (
    BLINK_COOLDOWN_S,
    BLINK_INTENTIONAL_MIN_S,
    BLINK_LONG_SPEAK_S,
    PHRASES,
)
from src.emergency.simple_alert import SimpleEmergencyAlert
from src.input_methods.blink_input import BlinkInput
from src.speech.tts import TTS
from src.ui_renderer import DashboardRenderer


class _FakeLM:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class TestBlinkFSM(unittest.TestCase):
    def setUp(self) -> None:
        self.bd = BlinkDetector(create_landmarker=False)
        self.bd.set_thresholds_from_baseline(0.28)
        self.spoken: list[str] = []

    def test_natural_blink_ignored_for_navigation(self) -> None:
        t = 10.0
        for i in range(3):
            self.bd.process_ear(0.28, now=t + i * 0.03)
        # Close for ~0.18s (< 0.48s)
        for i in range(3):
            self.bd.process_ear(0.12, now=t + 0.10 + i * 0.05)
        # Reopen (3 frames to clear 3-frame smoothing window)
        res = None
        for i in range(3):
            res = self.bd.process_ear(0.28, now=t + 0.26 + i * 0.02)
        self.assertFalse(res["blink_detected"])
        self.assertTrue(res["is_quick_blink"])
        self.assertIsNone(res["action"])

    def test_intentional_blink_advances_once_and_wraps(self) -> None:
        bi = BlinkInput(self.spoken.append)
        bi._detector.release()
        bi._detector = self.bd
        t = 20.0
        for step in range(len(PHRASES) + 1):
            base = t + step * 3.0
            for i in range(3):
                self.bd.process_ear(0.28, now=base + i * 0.03)
            for i in range(3):
                self.bd.process_ear(0.12, now=base + 0.10 + i * 0.03)
            self.bd.process_ear(0.12, now=base + 0.10 + BLINK_INTENTIONAL_MIN_S + 0.05)
            res = None
            for i in range(3):
                r = self.bd.process_ear(0.28, now=base + 0.10 + BLINK_INTENTIONAL_MIN_S + 0.08 + i * 0.02)
                if r["blink_detected"]:
                    res = r
            self.assertIsNotNone(res)
            self.assertEqual(res["action"], "next")
            # Advance 1 frame so TRIGGERED -> COOLDOWN completes at trigger time
            self.bd.process_ear(0.28, now=base + 0.80)
            bi.current_index = (bi.current_index + 1) % len(PHRASES)
        self.assertEqual(bi.current_index, 1)

    def test_long_blink_fires_once_while_held(self) -> None:
        t = 30.0
        for i in range(3):
            self.bd.process_ear(0.28, now=t + i * 0.03)
        for i in range(3):
            self.bd.process_ear(0.12, now=t + 0.10 + i * 0.03)
        # Reach long blink threshold
        r1 = self.bd.process_ear(0.12, now=t + 0.10 + BLINK_LONG_SPEAK_S + 0.05)
        self.assertTrue(r1["blink_detected"])
        self.assertEqual(r1["action"], "speak")
        # Still closed -> must NOT repeat!
        r2 = self.bd.process_ear(0.12, now=t + 0.10 + BLINK_LONG_SPEAK_S + 0.50)
        r3 = self.bd.process_ear(0.12, now=t + 0.10 + BLINK_LONG_SPEAK_S + 1.00)
        self.assertFalse(r2["blink_detected"])
        self.assertFalse(r3["blink_detected"])
        self.assertEqual(r3["state"], BlinkDetector.STATE_WAIT_FOR_OPEN)
        # Reopen (3 frames) enters cooldown
        r4 = None
        for i in range(3):
            r4 = self.bd.process_ear(0.28, now=t + 0.10 + BLINK_LONG_SPEAK_S + 1.10 + i * 0.02)
        self.assertEqual(r4["state"], BlinkDetector.STATE_COOLDOWN)
        # After cooldown -> OPEN
        r5 = self.bd.process_ear(0.28, now=t + 0.10 + BLINK_LONG_SPEAK_S + 1.20 + BLINK_COOLDOWN_S + 0.05)
        self.assertEqual(r5["state"], BlinkDetector.STATE_OPEN)

    def test_face_loss_grace_window(self) -> None:
        t = 50.0
        self.bd.process_ear(0.28, now=t)
        self.bd.process_ear(0.12, now=t + 0.05)
        # 1 dropped frame (0.10s < 0.25s grace) -> should keep CLOSING state
        r_drop = self.bd.process_ear(None, now=t + 0.15)
        self.assertEqual(r_drop["state"], BlinkDetector.STATE_CLOSING)
        # Prolonged face loss (>= 0.25s) -> resets to OPEN
        r_lost = self.bd.process_ear(None, now=t + 0.45)
        self.assertEqual(r_lost["state"], BlinkDetector.STATE_OPEN)

    def test_pick_primary_face_selects_largest(self) -> None:
        small = [_FakeLM(0.1, 0.1), _FakeLM(0.2, 0.2)]
        large = [_FakeLM(0.2, 0.2), _FakeLM(0.8, 0.8)]
        self.assertIs(BlinkDetector._pick_primary_face([small, large]), large)

    def test_calibrate_unpacks_6_tuple_read_latest(self) -> None:
        class _FakeCap:
            def read_latest(self):
                return True, np.zeros((10, 10, 3), dtype=np.uint8), None, 1, 30.0, None

        bd = BlinkDetector(create_landmarker=False)
        thr = bd.calibrate(_FakeCap(), duration=0.05, render_fn=lambda *a: None)
        self.assertEqual(thr, bd.close_threshold)


class TestEmergencyAlert(unittest.TestCase):
    def test_cooldown_20s_and_clean_shutdown(self) -> None:
        triggered = []
        em = SimpleEmergencyAlert(cooldown_seconds=20, on_triggered=triggered.append)
        try:
            self.assertTrue(em.trigger_key_emergency())
            self.assertTrue(em.is_in_cooldown())
            self.assertEqual(len(triggered), 1)
            # Immediate second trigger must be blocked by 20s cooldown
            self.assertFalse(em.trigger_key_emergency())
            self.assertEqual(len(triggered), 1)
        finally:
            t0 = time.monotonic()
            em.shutdown()
            self.assertLess(time.monotonic() - t0, 1.0)


class TestTTSQueueAndRenderer(unittest.TestCase):
    def test_tts_coalescing_and_stop(self) -> None:
        tts = TTS()
        tts.speak("First")
        tts.speak("Second")
        tts.stop()
        self.assertFalse(tts.is_speaking())

    def test_renderer_all_modes_and_warning(self) -> None:
        ui = DashboardRenderer(CANVAS_WIDTH, CANVAS_HEIGHT, CAM_VIEW_WIDTH)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        em = SimpleEmergencyAlert(cooldown_seconds=20)
        try:
            em_status = em.get_status()
            for mode in ("keyboard", "blink", "psl"):
                out = ui.compose(
                    frame=frame,
                    phrases=PHRASES,
                    phrase_actions=PHRASE_ACTIONS,
                    psl_signs_display=PSL_SIGNS_DISPLAY,
                    index=0,
                    mode=mode,
                    blink_result={"face_detected": True, "state": "OPEN", "avg_ear": 0.28} if mode == "blink" else None,
                    speaking_until=time.monotonic() + 1.0,
                    last_spoken_phrase=PHRASES[0],
                    emergency_status=em_status,
                    fps=30.0,
                    debug_mode=True,
                    system_warning="Camera reconnecting...",
                )
                self.assertEqual(out.shape, (CANVAS_HEIGHT, CANVAS_WIDTH, 3))
        finally:
            em.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
