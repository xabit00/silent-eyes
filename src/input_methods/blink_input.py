"""blink_input.py - Blink-based phrase navigation and speech selection."""

from __future__ import annotations

from typing import Callable, List, Optional

from src.blink_detector.blink_detector import BlinkDetector
from src.config import PHRASES
from src.input_methods.base import InputMethod


class BlinkInput(InputMethod):
    """
    Uses BlinkDetector's edge-triggered FSM:
    - Intentional blink (~0.48s-1.15s) advances to the next phrase once.
    - Long blink (>=1.20s) speaks the currently highlighted phrase once.
    """

    def __init__(self, on_select: Callable[[str], None], create_landmarker: bool = True) -> None:
        super().__init__(on_select)
        self._detector = BlinkDetector(create_landmarker=create_landmarker)
        self._index: int = 0
        self.last_result: dict = {}

    @property
    def detector(self) -> BlinkDetector:
        return self._detector

    @property
    def current_index(self) -> int:
        return self._index

    @current_index.setter
    def current_index(self, value: int) -> None:
        self._index = value % len(PHRASES)

    @property
    def current_phrase(self) -> str:
        return PHRASES[self._index]

    def calibrate(self, cap, render_fn=None) -> float:
        return self._detector.calibrate(cap, render_fn=render_fn)

    def reset(self) -> None:
        self._detector.reset_state()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.release()

    def handle_key(self, key: str) -> None:
        pass

    def get_available_phrases(self) -> List[str]:
        return list(PHRASES)

    def process_frame(self, frame, frame_rgb=None, now: Optional[float] = None) -> dict:
        """
        Analyse one camera frame and execute the resulting blink action at most once.
        Returns the full detector result dict.
        """
        result = self._detector.detect_blink(frame, frame_rgb=frame_rgb, now=now)
        self.last_result = result
        action = result.get("action")

        if action == "next":
            self._index = (self._index + 1) % len(PHRASES)
        elif action == "speak":
            self.on_select(PHRASES[self._index])

        return result

    def release(self) -> None:
        self._detector.release()
