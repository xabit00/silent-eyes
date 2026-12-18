"""tts.py - Non-blocking single-worker TTS using pyttsx3 with Windows COM init."""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

try:
    import pythoncom
except ImportError:
    pythoncom = None

import pyttsx3

from src.logger import get_logger

logger = get_logger("tts")


class TTS:
    """
    Runs all pyttsx3 speech inside a single dedicated daemon worker thread.
    Uses a latest-only coalescing queue so stale phrases are dropped and
    back-to-back duplicate phrases are skipped.
    """

    def __init__(self, rate: int = 165, duplicate_window_s: float = 1.2) -> None:
        self._rate = rate
        self._duplicate_window_s = duplicate_window_s

        self._cond = threading.Condition()
        self._pending_text: Optional[str] = None
        self._pending_rate: Optional[int] = None
        self._current_text: Optional[str] = None
        self._last_spoken_text: Optional[str] = None
        self._last_spoken_time: float = 0.0
        self._stop_requested = False
        self._last_error: Optional[str] = None

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="SilentEyes-TTSWorker",
            daemon=True,
        )
        self._worker.start()

    @property
    def last_error(self) -> Optional[str]:
        with self._cond:
            return self._last_error

    def is_speaking(self) -> bool:
        with self._cond:
            return self._current_text is not None or self._pending_text is not None

    def clear_pending(self) -> None:
        """Drop any queued, unstarted speech item."""
        with self._cond:
            self._pending_text = None
            self._pending_rate = None

    def speak(self, text: str, urgent: bool = False, rate: Optional[int] = None) -> None:
        """Queue text for non-blocking speech, replacing any unstarted stale item."""
        cleaned = (text or "").strip()
        if not cleaned:
            return

        now = time.monotonic()
        with self._cond:
            if self._stop_requested:
                return
            if not urgent:
                if cleaned == self._pending_text or cleaned == self._current_text:
                    return
                if (
                    cleaned == self._last_spoken_text
                    and (now - self._last_spoken_time) < self._duplicate_window_s
                ):
                    return

            self._pending_text = cleaned
            self._pending_rate = rate if rate is not None else self._rate
            self._cond.notify()

    def _speak_once_in_worker(self, text: str, rate: int) -> None:
        """Speak one phrase inside the dedicated COM-initialized worker thread."""
        engine = None
        try:
            # Create a fresh Engine instance on this worker thread to avoid the
            # pyttsx3 2.9x Windows SAPI5 bug where subsequent runAndWait() calls
            # become silent on OneCore voices.
            engine = pyttsx3.Engine(driverName="sapi5" if os.name == "nt" else None)
            engine.setProperty("rate", rate)
            engine.setProperty("volume", 1.0)
            engine.say(text)
            engine.runAndWait()
            with self._cond:
                self._last_error = None
        except Exception as exc:
            err_msg = f"TTS failed ({type(exc).__name__}): {exc}"
            logger.error(err_msg)
            with self._cond:
                self._last_error = err_msg
        finally:
            if engine is not None:
                try:
                    engine.proxy._driver.destroy()
                except Exception as exc:
                    logger.debug(f"TTS driver destroy note: {exc}")
                del engine

    def _worker_loop(self) -> None:
        com_initialized = False
        if os.name == "nt" and pythoncom is not None:
            try:
                pythoncom.CoInitialize()
                com_initialized = True
            except Exception as exc:
                logger.warning(f"COM CoInitialize warning: {exc}")

        try:
            while True:
                with self._cond:
                    while self._pending_text is None and not self._stop_requested:
                        self._cond.wait()

                    if self._stop_requested:
                        break

                    text = self._pending_text
                    rate = self._pending_rate if self._pending_rate is not None else self._rate
                    self._pending_text = None
                    self._pending_rate = None
                    self._current_text = text

                self._speak_once_in_worker(text, rate)

                with self._cond:
                    self._current_text = None
                    self._last_spoken_text = text
                    self._last_spoken_time = time.monotonic()
        except Exception as exc:
            err_msg = f"TTS worker crashed ({type(exc).__name__}): {exc}"
            logger.exception(err_msg)
            with self._cond:
                self._last_error = err_msg
        finally:
            if com_initialized and pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception as exc:
                    logger.debug(f"COM CoUninitialize warning: {exc}")

    def stop(self) -> None:
        """Stop the TTS worker cleanly without blocking the UI thread."""
        with self._cond:
            self._pending_text = None
            self._pending_rate = None
            self._stop_requested = True
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)
        logger.info("TTS worker stopped cleanly.")
