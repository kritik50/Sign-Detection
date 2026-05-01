"""Application configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Store runtime configuration for the sign detection application."""

    project_root: Path
    model_path: Path
    labels_path: Path
    camera_index: int = 0
    max_hands: int = 1
    confidence_threshold: float = 0.90
    prediction_buffer_size: int = 15
    stable_frame_threshold: int = 30

    @classmethod
    def from_project_root(cls, project_root: Path) -> "AppConfig":
        """Build configuration paths relative to the project root."""
        return cls(
            project_root=project_root,
            model_path=project_root / "Models" / "keras_model.h5",
            labels_path=project_root / "Models" / "labels.txt",
        )
