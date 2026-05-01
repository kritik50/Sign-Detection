"""Application entry point for real-time sign language detection."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from sign_detection.camera import ThreadedCamera
from sign_detection.config import AppConfig
from sign_detection.engine import SignLanguageInference


def configure_logging() -> None:
    """Configure structured application logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def main() -> int:
    """Start the webcam app and keep the UI responsive during inference."""
    configure_logging()
    config = AppConfig.from_project_root(PROJECT_ROOT)

    try:
        engine = SignLanguageInference(config)
    except Exception as exc:
        logging.error("Engine initialization failed: %s", exc)
        return 1

    try:
        camera = ThreadedCamera(config.camera_index)
    except Exception as exc:
        logging.error("Camera initialization failed: %s", exc)
        engine.close()
        return 1

    previous_time = time.perf_counter()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue

            result = engine.predict(frame)
            current_time = time.perf_counter()
            elapsed = current_time - previous_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            previous_time = current_time

            annotated_frame = engine.draw_result(frame, result, fps)
            cv2.imshow("Sign Language Detection", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logging.info("Quit requested by user.")
                break
            if key == ord("c"):
                engine.sentence_constructor.clear_sentence()
                logging.info("Sentence cleared.")
            if key == ord("b"):
                engine.sentence_constructor.backspace()
                logging.info("Backspace applied to sentence.")
    finally:
        camera.release()
        engine.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
