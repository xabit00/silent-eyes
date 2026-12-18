"""psl_input.py - PSL Sign Language recognition input method."""

from __future__ import annotations

from typing import Callable, List, Optional

from src.input_methods.base import InputMethod
from src.psl_recognizer.psl_recognizer import PSLRecognizer, create_psl_recognizer


class PSLInput(InputMethod):
    """Recognizes PSL signs from camera and speaks the translated text."""

    def __init__(self, on_select: Callable[[str], None]) -> None:
        super().__init__(on_select)
        self._recognizer = create_psl_recognizer()
        self._enabled = self._recognizer.available

    def is_available(self) -> bool:
        return self._recognizer.available

    @property
    def last_debug_info(self) -> dict:
        return self._recognizer.last_debug_info

    def reset(self) -> None:
        self._recognizer.reset_state()

    def start(self) -> None:
        if self._recognizer.available:
            print("[PSL Input] Started - Show PSL signs to camera")
        else:
            print("[PSL Input] Warning: Model file 'hand_landmarker.task' missing. PSL is disabled.")

    def stop(self) -> None:
        self.release()

    def handle_key(self, key: str) -> None:
        if key.lower() == "p":
            if not self._recognizer.available:
                print("[PSL Input] Cannot enable: hand_landmarker.task model file is missing.")
                self._enabled = False
            else:
                self._enabled = not self._enabled
                print(f"[PSL Input] {'Enabled' if self._enabled else 'Disabled'}")

    def get_available_phrases(self) -> List[str]:
        return self._recognizer.get_available_signs() if self._recognizer.available else []

    def draw_hands(self, frame) -> None:
        """Draw live hand skeletons and joints on the camera frame."""
        if self._recognizer.available:
            self._recognizer.draw_landmarks(frame)

    @property
    def last_recognized(self) -> str:
        return self._recognizer._last_recognized

    def process_frame(self, frame, frame_rgb=None, now: Optional[float] = None) -> Optional[str]:
        """Analyse one camera frame; returns recognized PSL phrase or None."""
        if not self._recognizer.available or not self._enabled:
            return None

        result = self._recognizer.recognize(frame, frame_rgb=frame_rgb, now=now)
        if result:
            self.on_select(result)
            return result
        return None

    def release(self) -> None:
        self._recognizer.shutdown()
