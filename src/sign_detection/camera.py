"""Threaded camera capture utilities."""

from __future__ import annotations

import logging
import threading
from typing import Optional

import cv2
import numpy as np


class ThreadedCamera:
    """Continuously capture webcam frames on a background thread."""

    def __init__(self, camera_index: int = 0) -> None:
        """Initialize the camera and start the capture worker."""
        self._capture = cv2.VideoCapture(camera_index)
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open camera index {camera_index}.")

        self._frame_lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        logging.info("Threaded camera initialized on index %s.", camera_index)

    def _reader(self) -> None:
        """Read frames from the camera until the stream is stopped."""
        while self._running:
            success, frame = self._capture.read()
            if not success:
                logging.error("Camera frame capture failed.")
                continue

            with self._frame_lock:
                self._frame = frame

    def read(self) -> Optional[np.ndarray]:
        """Return the most recent frame captured by the background thread."""
        with self._frame_lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def release(self) -> None:
        """Stop the capture thread and release camera resources."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._capture.release()
        logging.info("Threaded camera released.")
