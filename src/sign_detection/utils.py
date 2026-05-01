"""Shared utility helpers for sign language inference."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional


def load_labels(labels_path: Path) -> list[str]:
    """Load label names from a Teachable Machine style labels file."""
    labels: list[str] = []
    with labels_path.open("r", encoding="utf-8") as file_pointer:
        for raw_line in file_pointer:
            line = raw_line.strip()
            if not line:
                continue
            _, _, label = line.partition(" ")
            labels.append(label or line)
    return labels


@dataclass
class PredictionSmoother:
    """Apply majority-vote smoothing over a fixed prediction history."""

    buffer_size: int
    history: Deque[str] = field(init=False)

    def __post_init__(self) -> None:
        """Initialize the circular prediction buffer."""
        self.history = deque(maxlen=self.buffer_size)

    def reset(self) -> None:
        """Clear all buffered predictions."""
        self.history.clear()

    def update(self, label: Optional[str]) -> Optional[str]:
        """Add a label and return the current majority-voted result."""
        if label is None:
            self.reset()
            return None

        self.history.append(label)
        counts = Counter(self.history)
        return counts.most_common(1)[0][0]


@dataclass
class SentenceConstructor:
    """Append characters only after a stable gesture hold threshold."""

    stable_frame_threshold: int
    sentence: str = ""
    _active_label: Optional[str] = None
    _stable_frames: int = 0
    _locked_label: Optional[str] = None

    def reset(self) -> None:
        """Reset the tracked stability state without clearing the sentence."""
        self._active_label = None
        self._stable_frames = 0
        self._locked_label = None

    def clear_sentence(self) -> None:
        """Clear the built sentence and reset gesture tracking."""
        self.sentence = ""
        self.reset()

    def backspace(self) -> None:
        """Remove the last character from the current sentence."""
        self.sentence = self.sentence[:-1]
        self.reset()

    def update(self, label: Optional[str]) -> str:
        """Track stability and append a label once it is held long enough."""
        if label is None:
            self.reset()
            return self.sentence

        if label == self._active_label:
            self._stable_frames += 1
        else:
            self._active_label = label
            self._stable_frames = 1
            self._locked_label = None

        if (
            self._stable_frames >= self.stable_frame_threshold
            and self._locked_label != label
        ):
            self.sentence += label
            self._locked_label = label

        return self.sentence
