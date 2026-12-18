"""app.py - Silent Eyes: Assistive AAC Dashboard with Async Detection & Emergency Alerts."""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.config import (
    BLINK_CALIBRATION_SECONDS,
    PHRASES,
)
from src.input_methods.blink_input import BlinkInput
from src.input_methods.psl_input import PSLInput
from src.logger import get_logger, setup_logging
from src.speech.tts import TTS
from src.ui_renderer import DashboardRenderer

logger = get_logger("app")

# Simple Local Emergency Alert (PC beep only - no external dependencies)
try:
    from src.emergency.simple_alert import create_simple_alert
    EMERGENCY_AVAILABLE = True
except ImportError as exc:
    logger.warning(f"Emergency system not available: {exc}")
    EMERGENCY_AVAILABLE = False

# ── Application Modes ──────────────────────────────────────────────────────────
_MODE_KEYBOARD = "keyboard"
_MODE_BLINK    = "blink"
_MODE_PSL      = "psl"

# ── Virtual Key Codes (Windows OpenCV) ─────────────────────────────────────────
_KEY_UP    = 2490368
_KEY_DOWN  = 2621440
_KEY_ENTER = 13
_KEY_Q     = ord("q")
_KEY_M     = ord("m")
_KEY_F     = ord("f")
_KEY_C     = ord("c")
_KEY_D     = ord("d")
_KEY_9     = ord("9")

# ── Resolution Standards (16:9 HD) ────────────────────────────────────────────
CANVAS_WIDTH   = 1280
CANVAS_HEIGHT  = 720
CAM_VIEW_WIDTH = 840
SIDEBAR_WIDTH  = CANVAS_WIDTH - CAM_VIEW_WIDTH  # 440 px

# ── AAC Phrase Metadata (Clear Actions for Instant Recognition) ───────────────
PHRASE_ACTIONS = [
    {"action": "WATER",       "sub": "Please give me water.",  "icon": "[ 1 ]", "color": (255, 180, 40)},
    {"action": "FOOD",        "sub": "Please give me food.",   "icon": "[ 2 ]", "color": (80, 200, 255)},
    {"action": "ASSISTANCE",  "sub": "Please come here.",      "icon": "[ 3 ]", "color": (80, 100, 255)},
    {"action": "YES",         "sub": "That is correct.",       "icon": "[ 4 ]", "color": (100, 225, 80)},
    {"action": "NO",          "sub": "That is not correct.",   "icon": "[ 5 ]", "color": (80, 80, 240)},
]

# ── PSL Sign Language Gestures Display ─────────────────────────────────────────
PSL_SIGNS_DISPLAY = [
    {"action": "YES",        "sub": "Thumbs Up",                        "text": "Yes",           "icon": "1 Hand"},
    {"action": "NO",         "sub": "Index Finger Pointing Up",         "text": "No",            "icon": "1 Hand"},
    {"action": "WATER",      "sub": "3 Fingers Extended (W Sign)",     "text": "I need water",   "icon": "1 Hand"},
    {"action": "FOOD",       "sub": "Pinch Fingers to Thumb (Eating)",  "text": "I need food",    "icon": "1 Hand"},
    {"action": "HELP",       "sub": "Fist Resting on Flat Palm",        "text": "I need help",    "icon": "2 Hands"},
    {"action": "PAIN",       "sub": "Point Both Index Tips Together",   "text": "I have pain",    "icon": "2 Hands"},
    {"action": "THANK YOU",  "sub": "Open Flat Palm to Camera",         "text": "Thank you",      "icon": "1 Hand"},
    {"action": "AGREE",      "sub": "Two Fingers V / Peace Sign",       "text": "Yes, I agree",   "icon": "1 Hand"},
]


class ThreadedCamera:
    """
    Captures camera frames in a dedicated daemon thread, keeping only the latest
    frame (discarding stale buffered frames), standardizing mirror + optional BGR->RGB,
    and handling reconnects cleanly without blocking the UI thread.
    """

    def __init__(self, src, width: int = 640, height: int = 480, fps: int = 30, mirror: bool = True) -> None:
        self.src = src
        self.req_width = width
        self.req_height = height
        self.req_fps = fps
        self.mirror = mirror

        self.lock = threading.Lock()
        self.ret = False
        self.frame: Optional[np.ndarray] = None
        self.frame_rgb: Optional[np.ndarray] = None
        self.frame_id = 0
        self.fps = 0.0
        self.need_rgb = True
        self.last_error: Optional[str] = None
        self.running = True

        self.cap = self._open_capture()
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self._store_frame(frame)
            else:
                self.last_error = "Camera opened but returned no initial frame."
        else:
            self.last_error = f"Camera source '{src}' unavailable; retrying..."

        self.thread = threading.Thread(
            target=self._worker,
            name="SilentEyes-CameraWorker",
            daemon=True,
        )
        self.thread.start()

    def set_need_rgb(self, need_rgb: bool) -> None:
        with self.lock:
            self.need_rgb = bool(need_rgb)

    def _open_capture(self):
        cap = None
        if isinstance(self.src, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = None

        if cap is None:
            cap = cv2.VideoCapture(self.src)

        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            except Exception as exc:
                logger.debug(f"Camera property config note: {exc}")
        return cap

    def _store_frame(self, raw_frame: np.ndarray) -> None:
        frame_bgr = cv2.flip(raw_frame, 1) if self.mirror else raw_frame
        with self.lock:
            need_rgb = self.need_rgb
        frame_rgb = (
            np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if need_rgb
            else None
        )
        with self.lock:
            self.ret = True
            self.frame = frame_bgr
            self.frame_rgb = frame_rgb
            self.frame_id += 1
            self.last_error = None

    def _worker(self) -> None:
        fail_count = 0
        last_ts = time.monotonic()

        try:
            while self.running:
                if self.cap is None or not self.cap.isOpened():
                    with self.lock:
                        self.ret = False
                        self.last_error = "Camera disconnected — reconnecting..."
                    time.sleep(0.35)
                    if not self.running:
                        break
                    self.cap = self._open_capture()
                    fail_count = 0
                    continue

                ret, raw_frame = self.cap.read()
                now = time.monotonic()

                if ret and raw_frame is not None:
                    fail_count = 0
                    dt = now - last_ts
                    last_ts = now
                    if dt > 0:
                        inst_fps = 1.0 / dt
                        self.fps = inst_fps if self.fps == 0.0 else (0.85 * self.fps + 0.15 * inst_fps)
                    self._store_frame(raw_frame)
                else:
                    fail_count += 1
                    time.sleep(0.01)
                    if fail_count >= 25:
                        logger.warning("Camera stream dropped after 25 failed reads; reconnecting.")
                        try:
                            self.cap.release()
                        except Exception as exc:
                            logger.debug(f"Camera release note during reconnect: {exc}")
                        self.cap = None
                        with self.lock:
                            self.ret = False
                            self.last_error = "Camera stream lost — reconnecting..."
                        time.sleep(0.4)
        except Exception as exc:
            logger.exception(f"Camera worker crashed: {exc}")
            with self.lock:
                self.ret = False
                self.last_error = f"Camera worker error: {exc}"

    def read(self):
        """Return (ret, frame_bgr) for standard OpenCV callers such as calibration."""
        with self.lock:
            if self.ret and self.frame is not None:
                return True, self.frame.copy()
            return False, None

    def read_latest(self):
        """Return (ret, frame_bgr, frame_rgb, frame_id, cam_fps, error_msg) using latest frame."""
        with self.lock:
            if self.ret and self.frame is not None:
                return True, self.frame, self.frame_rgb, self.frame_id, self.fps, self.last_error
            return False, None, None, self.frame_id, self.fps, self.last_error

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def release(self) -> None:
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as exc:
                logger.debug(f"Camera release warning: {exc}")
            self.cap = None
        logger.info("ThreadedCamera released cleanly.")


class DetectionWorker:
    """
    Runs MediaPipe Blink/PSL inference off the main UI thread using a latest-only
    frame slot so stale frames are dropped and the UI loop never blocks.
    """

    def __init__(self, blink_input: BlinkInput, psl_input: PSLInput, emergency_system=None) -> None:
        self._blink = blink_input
        self._psl = psl_input
        self._emergency = emergency_system

        self._cond = threading.Condition()
        self._running = True
        self._paused = False
        self._pending: Optional[tuple] = None  # (mode, frame_bgr, frame_rgb, index)

        self._res_lock = threading.Lock()
        self._latest_blink_result: Optional[dict] = None
        self._latest_psl_debug: Optional[dict] = None
        self._latest_psl_landmarks = None
        self._latest_index: Optional[int] = None
        self._last_error: Optional[str] = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="SilentEyes-DetectionWorker",
            daemon=True,
        )
        self._thread.start()

    def submit(self, mode: str, frame_bgr: np.ndarray, frame_rgb: Optional[np.ndarray], index: int) -> None:
        with self._cond:
            if not self._running or self._paused:
                return
            self._pending = (mode, frame_bgr, frame_rgb, index)
            self._cond.notify()

    def set_paused(self, paused: bool) -> None:
        with self._cond:
            self._paused = paused
            if paused:
                self._pending = None

    def clear_results(self) -> None:
        with self._res_lock:
            self._latest_blink_result = None
            self._latest_psl_debug = None
            self._latest_psl_landmarks = None
            self._latest_index = None

    def get_latest(self):
        with self._res_lock:
            return (
                self._latest_blink_result,
                self._latest_index,
                self._latest_psl_debug,
                self._latest_psl_landmarks,
                self._last_error,
            )

    def sync_index(self, new_index: int) -> None:
        with self._res_lock:
            self._latest_index = new_index

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and self._running:
                    self._cond.wait()
                if not self._running:
                    break
                job = self._pending
                self._pending = None

            mode, frame_bgr, frame_rgb, req_index = job
            now_mono = time.monotonic()

            try:
                if mode == _MODE_BLINK:
                    with self._res_lock:
                        base_idx = self._latest_index if self._latest_index is not None else req_index
                    self._blink.current_index = base_idx
                    b_res = self._blink.process_frame(frame_bgr, frame_rgb=frame_rgb, now=now_mono)
                    if b_res.get("action") == "next":
                        logger.info(f"[Blink] Next -> phrase {self._blink.current_index + 1}: {PHRASES[self._blink.current_index]}")
                    if self._emergency and b_res.get("is_quick_blink"):
                        self._emergency.trigger_blink()
                    with self._res_lock:
                        self._latest_blink_result = b_res
                        self._latest_index = self._blink.current_index
                        self._last_error = None

                elif mode == _MODE_PSL:
                    self._psl.process_frame(frame_bgr, frame_rgb=frame_rgb, now=now_mono)
                    with self._res_lock:
                        self._latest_psl_debug = self._psl.last_debug_info
                        self._latest_psl_landmarks = self._psl._recognizer._latest_result
                        self._last_error = None
            except Exception as exc:
                logger.exception(f"Detection worker error in mode '{mode}': {exc}")
                with self._res_lock:
                    self._last_error = f"Detector error: {exc}"

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._pending = None
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        logger.info("DetectionWorker stopped cleanly.")


def _pick_camera():
    """Prompt user for camera selection."""
    print("\n" + "=" * 50)
    print("      SILENT EYES — CAMERA SETUP")
    print("=" * 50)
    print("  [1] Laptop Integrated Webcam")
    print("  [2] Phone Camera (IP Webcam / DroidCam WiFi)")
    print("-" * 50)
    choice = input("Select option [1 or 2]: ").strip()

    if choice == "2":
        url = input("Enter Phone Stream URL (e.g. http://10.174.242.249:8080): ").strip()
        if url.startswith("http://") or url.startswith("https://"):
            if not url.endswith("/video"):
                url = url.rstrip("/") + "/video"
        cam = ThreadedCamera(url)
    else:
        cam = ThreadedCamera(0)

    return cam


_RENDERER = DashboardRenderer(CANVAS_WIDTH, CANVAS_HEIGHT, CAM_VIEW_WIDTH)

# Emergency UI banner state (monotonic clock)
_emergency_status_text = ""
_emergency_triggered = False
_emergency_trigger_time = 0.0


def _on_emergency_triggered(trigger_type: str):
    global _emergency_status_text, _emergency_triggered, _emergency_trigger_time
    _emergency_triggered = True
    _emergency_trigger_time = time.monotonic()
    _emergency_status_text = f"ALERT! ({trigger_type})"
    logger.warning(f"EMERGENCY TRIGGERED: {trigger_type}")


def _on_cooldown_change(remaining: int):
    pass


def _compose_interface(
    frame: np.ndarray,
    phrases: list,
    index: int,
    mode: str,
    blink_result: Optional[dict],
    speaking_until: float,
    last_spoken_phrase: str,
    emergency_system=None,
    fps: float = 0.0,
    debug_mode: bool = False,
    psl_debug: Optional[dict] = None,
    system_warning: str = "",
) -> np.ndarray:
    """Delegate dashboard composition to the Presentation-layer renderer."""
    em_status = emergency_system.get_status() if (EMERGENCY_AVAILABLE and emergency_system) else None
    em_cd_total = getattr(emergency_system, "cooldown_seconds", 20) if emergency_system else 20
    return _RENDERER.compose(
        frame=frame,
        phrases=phrases,
        phrase_actions=PHRASE_ACTIONS,
        psl_signs_display=PSL_SIGNS_DISPLAY,
        index=index,
        mode=mode,
        blink_result=blink_result,
        speaking_until=speaking_until,
        last_spoken_phrase=last_spoken_phrase,
        emergency_status=em_status,
        emergency_triggered=_emergency_triggered,
        emergency_status_text=_emergency_status_text,
        emergency_cooldown_total=em_cd_total,
        fps=fps,
        debug_mode=debug_mode,
        psl_debug=psl_debug,
        system_warning=system_warning,
    )


def run() -> None:
    global _emergency_triggered, _emergency_status_text
    setup_logging()
    logger.info("Starting Silent Eyes application.")

    tts = TTS()
    emergency_system = None
    emergency_init_error = ""
    if EMERGENCY_AVAILABLE:
        try:
            emergency_system = create_simple_alert(
                cooldown_seconds=20,
                on_triggered=_on_emergency_triggered,
                on_cooldown_change=_on_cooldown_change,
            )
            logger.info("Local emergency alert system initialized.")
        except Exception as exc:
            emergency_init_error = f"Emergency init failed: {exc}"
            logger.error(emergency_init_error)
            emergency_system = None
    else:
        emergency_init_error = "Emergency module unavailable."

    last_spoken_phrase = ""
    speaking_until = 0.0

    def speak(phrase: str) -> None:
        nonlocal last_spoken_phrase, speaking_until
        logger.info(f"[Speaking] {phrase}")
        last_spoken_phrase = phrase
        speaking_until = time.monotonic() + 2.0
        tts.speak(phrase)

    mode = input("Choose mode [blink / keyboard / psl] (default: blink): ").strip().lower()
    if mode not in (_MODE_KEYBOARD, _MODE_BLINK, _MODE_PSL):
        mode = _MODE_BLINK

    cam = _pick_camera()
    cam.set_need_rgb(mode != _MODE_KEYBOARD)

    cv2.namedWindow("Silent Eyes", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Silent Eyes", CANVAS_WIDTH, CANVAS_HEIGHT)
    if os.name == "nt":
        try:
            import ctypes
            hwnd = ctypes.windll.user32.FindWindowW(None, "Silent Eyes")
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception as exc:
            logger.debug(f"Window focus note: {exc}")

    blink = BlinkInput(speak)
    psl = PSLInput(speak)
    detector_worker = DetectionWorker(blink, psl, emergency_system=emergency_system)
    index = 0
    f_key_down_time: Optional[float] = None
    placeholder_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _render_calib(raw_frame, remaining, progress, ear, sample_count):
        screen = _RENDERER.compose_calibration(raw_frame, remaining, progress, ear, sample_count)
        cv2.imshow("Silent Eyes", screen)
        cv2.waitKey(1)

    if mode == _MODE_BLINK and cam.isOpened():
        detector_worker.set_paused(True)
        blink.calibrate(cam, render_fn=_render_calib)
        detector_worker.set_paused(False)

    last_frame_id = -1
    ui_fps = 0.0
    last_loop_ts = time.monotonic()
    debug_mode = False

    logger.info("Silent Eyes Dashboard running.")
    print("[Ready] Silent Eyes Dashboard Running.")
    print("  Blink mode: ~0.5s blink = Next phrase | ~1.2s hold / ENTER = Speak | [C] Recalibrate | [D] Debug")
    print("  Emergency: [9] Key | Hold [F] 3s | Triple quick blink (20s cooldown)")

    try:
        while True:
            # Exit cleanly if user closed the OpenCV window via [X]
            try:
                if cv2.getWindowProperty("Silent Eyes", cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Window closed by user.")
                    break
            except Exception as exc:
                logger.debug(f"Window property check note: {exc}")

            ret, frame, frame_rgb, frame_id, cam_fps, cam_err = cam.read_latest()
            now_mono = time.monotonic()

            if _emergency_triggered and (now_mono - _emergency_trigger_time) > 3.0:
                _emergency_triggered = False
                _emergency_status_text = ""

            if ret and frame is not None:
                if frame_id != last_frame_id:
                    last_frame_id = frame_id
                    dt = now_mono - last_loop_ts
                    last_loop_ts = now_mono
                    if dt > 0:
                        inst_fps = 1.0 / dt
                        ui_fps = inst_fps if ui_fps == 0.0 else (0.85 * ui_fps + 0.15 * inst_fps)

                    if mode in (_MODE_BLINK, _MODE_PSL):
                        detector_worker.submit(mode, frame, frame_rgb, index)

                b_res, det_idx, psl_dbg, psl_lm, det_err = detector_worker.get_latest()
                if mode == _MODE_BLINK and det_idx is not None:
                    index = det_idx

                display_frame = frame
                if mode == _MODE_PSL and psl_lm is not None:
                    display_frame = frame.copy()
                    psl._recognizer.draw_landmarks(display_frame, psl_lm)
            else:
                display_frame = placeholder_frame
                b_res, psl_dbg, det_err = None, None, None

            # Surface any active system error (never silent)
            sys_warn = cam_err or tts.last_error or det_err or emergency_init_error or ""
            if tts.last_error:
                effective_speaking_until = 0.0
            elif tts.is_speaking():
                effective_speaking_until = max(speaking_until, now_mono + 0.15)
            else:
                effective_speaking_until = speaking_until if now_mono < speaking_until else 0.0

            display_fps = cam_fps if cam_fps > 0 else ui_fps
            interface = _compose_interface(
                display_frame,
                PHRASES,
                index,
                mode,
                b_res if mode == _MODE_BLINK else None,
                effective_speaking_until,
                last_spoken_phrase,
                emergency_system,
                fps=display_fps,
                debug_mode=debug_mode,
                psl_debug=psl_dbg if mode == _MODE_PSL else None,
                system_warning=sys_warn,
            )
            cv2.imshow("Silent Eyes", interface)

            raw = cv2.waitKeyEx(1 if (ret and frame is not None) else 15)
            if raw == -1:
                continue

            key = (raw & 0xFF) if raw not in (_KEY_UP, _KEY_DOWN) else -1
            f_pressed = (key in (_KEY_F, ord("F")))
            if EMERGENCY_AVAILABLE and emergency_system:
                if f_pressed:
                    if f_key_down_time is None:
                        f_key_down_time = now_mono
                    elif (now_mono - f_key_down_time) >= 3.0:
                        logger.warning("[EMERGENCY] Long press 'F' detected!")
                        emergency_system._trigger("long_press")
                        f_key_down_time = None
                else:
                    f_key_down_time = None

            if key in (_KEY_Q, ord("Q")):
                break
            elif key in (_KEY_M, ord("M")):
                detector_worker.set_paused(True)
                blink.reset()
                psl.reset()
                detector_worker.clear_results()

                if mode == _MODE_KEYBOARD:
                    mode = _MODE_BLINK
                    cam.set_need_rgb(True)
                    if not blink.detector.calibrated and cam.isOpened():
                        blink.calibrate(cam, render_fn=_render_calib)
                elif mode == _MODE_BLINK:
                    if psl.is_available():
                        mode = _MODE_PSL
                        cam.set_need_rgb(True)
                    else:
                        logger.warning("PSL mode skipped ('hand_landmarker.task' missing)")
                        mode = _MODE_KEYBOARD
                        cam.set_need_rgb(False)
                else:
                    mode = _MODE_KEYBOARD
                    cam.set_need_rgb(False)

                detector_worker.sync_index(index)
                detector_worker.set_paused(False)
                logger.info(f"Switched mode to {mode}")
            elif key in (_KEY_C, ord("C")):
                if mode == _MODE_BLINK and cam.isOpened():
                    detector_worker.set_paused(True)
                    blink.calibrate(cam, render_fn=_render_calib)
                    detector_worker.clear_results()
                    detector_worker.sync_index(index)
                    detector_worker.set_paused(False)
            elif key in (_KEY_D, ord("D")):
                debug_mode = not debug_mode
                logger.info(f"Debug overlay {'ON' if debug_mode else 'OFF'}")
            elif raw == _KEY_UP:
                index = (index - 1) % len(PHRASES)
                blink.current_index = index
                detector_worker.sync_index(index)
            elif raw == _KEY_DOWN:
                index = (index + 1) % len(PHRASES)
                blink.current_index = index
                detector_worker.sync_index(index)
            elif key == _KEY_ENTER:
                speak(PHRASES[index])
            elif key == _KEY_9:
                if emergency_system:
                    logger.warning("[EMERGENCY] Key 9 pressed!")
                    emergency_system.trigger_key_emergency()
            elif 0 <= key < 256:
                ch = chr(key)
                if ch.isdigit():
                    idx = int(ch) - 1
                    if 0 <= idx < len(PHRASES):
                        index = idx
                        blink.current_index = index
                        detector_worker.sync_index(index)

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    finally:
        detector_worker.stop()
        cam.release()
        blink.release()
        psl.release()
        tts.stop()
        if emergency_system:
            emergency_system.shutdown()
        cv2.destroyAllWindows()
        logger.info("Silent Eyes stopped cleanly.")


if __name__ == "__main__":
    run()
