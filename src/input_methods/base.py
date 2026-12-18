"""Abstract base class for input methods (Strategy pattern)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List


class InputMethod(ABC):
    """Interface all input methods must implement."""

    def __init__(self, on_select: Callable[[str], None]) -> None:
        """
        Parameters
        ----------
        on_select: callable
            Called with the chosen phrase when the user confirms a selection.
        """
        self.on_select = on_select

    @abstractmethod
    def start(self) -> None:
        """Initialize any resources (e.g., windows, listeners)."""

    @abstractmethod
    def stop(self) -> None:
        """Release resources."""

    @abstractmethod
    def handle_key(self, key: str) -> None:
        """
        Process a raw key press.

        Parameters
        ----------
        key: str
            Single character representing the key pressed (e.g., '1', 'M', '\r').
        """
        ...

    @abstractmethod
    def get_available_phrases(self) -> List[str]:
        """Return the list of phrases that can be selected."""
