"""Core inference engine for sign language detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from .config import AppConfig
from .utils import PredictionSmoother, SentenceConstructor, load_labels


@dataclass
class InferenceResult:
    """Represent the outcome of a single inference pass."""

    raw_label: Optional[str]
    stable_label: Optional[str]
    confidence: float
    accepted: bool
    sentence: str
    bounding_box: Optional[tuple[int, int, int, int]]
    mode: str


class SignLanguageInference:
    """Run hand landmark extraction, classification, smoothing, and decoding."""

    def __init__(self, config: AppConfig) -> None:
        """Load runtime assets and initialize the inference pipeline."""
        self.config = config
        self.labels = self._load_labels()
        self.model = self._load_model()
        self.mode = self._resolve_inference_mode()
        self.smoother = PredictionSmoother(config.prediction_buffer_size)
        self.sentence_constructor = SentenceConstructor(
            stable_frame_threshold=config.stable_frame_threshold
        )
        self._hands = self._build_hand_tracker()

        logging.info(
            "Inference engine initialized in %s mode with %s labels.",
            self.mode,
            len(self.labels),
        )

    def _load_labels(self) -> list[str]:
        """Load label names from disk with descriptive validation."""
        if not self.config.labels_path.exists():
            raise FileNotFoundError(
                f"Labels file not found: {self.config.labels_path}"
            )
        labels = load_labels(self.config.labels_path)
        if not labels:
            raise ValueError(
                f"No labels found in {self.config.labels_path}."
            )
        return labels

    def _load_model(self) -> tf.keras.Model:
        """Load the Keras model from disk with robust error reporting."""
        if not self.config.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.config.model_path}"
            )

        try:
            model = tf.keras.models.load_model(
                self.config.model_path,
                compile=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model from {self.config.model_path}: {exc}"
            ) from exc

        return model

    def _resolve_inference_mode(self) -> str:
        """Choose landmark or legacy-image inference based on model input shape."""
        input_shape = getattr(self.model, "input_shape", None)
        if input_shape is None:
            raise ValueError("Loaded model does not expose an input shape.")

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        shape_without_batch = tuple(
            dimension for dimension in input_shape[1:] if dimension is not None
        )

        if len(shape_without_batch) == 1 and shape_without_batch[0] == 63:
            return "landmarks"

        if shape_without_batch == (224, 224, 3):
            logging.info(
                "Detected legacy image model input shape %s. "
                "Landmark extraction will still run for tracking, but "
                "classification will use an image fallback until the model "
                "is retrained on 63-value hand landmark vectors.",
                shape_without_batch,
            )
            return "image"

        raise ValueError(
            "Unsupported model input shape "
            f"{shape_without_batch}. Expected either 63 landmarks or "
            "a legacy (224, 224, 3) image model."
        )

    def _build_hand_tracker(self) -> Any:
        """Create the MediaPipe Hands detector."""
        return mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_hands,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _extract_hand_features(
        self,
        frame: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
        """Extract normalized landmark features and a bounding box from a frame."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return None, None

        hand_landmarks = results.multi_hand_landmarks[0]
        height, width, _ = frame.shape

        coordinates = np.array(
            [
                [landmark.x, landmark.y, landmark.z]
                for landmark in hand_landmarks.landmark
            ],
            dtype=np.float32,
        )

        wrist = coordinates[0].copy()
        relative_coordinates = coordinates - wrist
        max_distance = float(
            np.max(np.linalg.norm(relative_coordinates, axis=1))
        )
        if max_distance > 0:
            relative_coordinates /= max_distance

        x_coordinates = np.clip(coordinates[:, 0] * width, 0, width - 1)
        y_coordinates = np.clip(coordinates[:, 1] * height, 0, height - 1)
        x_min = int(np.min(x_coordinates))
        y_min = int(np.min(y_coordinates))
        x_max = int(np.max(x_coordinates))
        y_max = int(np.max(y_coordinates))

        bounding_box = (x_min, y_min, x_max - x_min, y_max - y_min)
        flattened = relative_coordinates.flatten()
        return flattened, bounding_box

    def _prepare_landmark_tensor(self, features: np.ndarray) -> np.ndarray:
        """Prepare flattened hand landmarks for landmark-model inference."""
        return np.expand_dims(features.astype(np.float32), axis=0)

    def _prepare_image_tensor(
        self,
        frame: np.ndarray,
        bounding_box: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Prepare a legacy white-canvas hand image for image-model inference."""
        x, y, width, height = bounding_box
        padding = 20
        canvas_size = 300
        frame_height, frame_width, _ = frame.shape

        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(frame_width, x + width + padding)
        y_end = min(frame_height, y + height + padding)

        crop = frame[y_start:y_end, x_start:x_end]
        if crop.size == 0:
            raise ValueError("Computed crop is empty for legacy image inference.")

        crop_height, crop_width = crop.shape[:2]
        canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
        aspect_ratio = crop_height / crop_width

        if aspect_ratio > 1:
            scale = canvas_size / crop_height
            resized_width = max(1, int(round(crop_width * scale)))
            resized_crop = cv2.resize(crop, (resized_width, canvas_size))
            width_gap = (canvas_size - resized_width) // 2
            canvas[:, width_gap:width_gap + resized_width] = resized_crop
        else:
            scale = canvas_size / crop_width
            resized_height = max(1, int(round(crop_height * scale)))
            resized_crop = cv2.resize(crop, (canvas_size, resized_height))
            height_gap = (canvas_size - resized_height) // 2
            canvas[height_gap:height_gap + resized_height, :] = resized_crop

        resized = cv2.resize(canvas, (224, 224))
        normalized = (resized.astype(np.float32) / 127.5) - 1.0
        return np.expand_dims(normalized, axis=0)

    def _predict_from_tensor(self, tensor: np.ndarray) -> tuple[str, float]:
        """Run the loaded model and return the top label and confidence."""
        probabilities = self.model.predict(tensor, verbose=0)[0]
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
        return self.labels[best_index], confidence

    def predict(self, frame: np.ndarray) -> InferenceResult:
        """Run one end-to-end inference pass on a camera frame."""
        features, bounding_box = self._extract_hand_features(frame)
        if features is None or bounding_box is None:
            stable_label = self.smoother.update(None)
            sentence = self.sentence_constructor.update(stable_label)
            return InferenceResult(
                raw_label=None,
                stable_label=stable_label,
                confidence=0.0,
                accepted=False,
                sentence=sentence,
                bounding_box=None,
                mode=self.mode,
            )

        try:
            if self.mode == "landmarks":
                tensor = self._prepare_landmark_tensor(features)
            else:
                tensor = self._prepare_image_tensor(frame, bounding_box)

            raw_label, confidence = self._predict_from_tensor(tensor)
        except Exception as exc:
            logging.error("Inference failed: %s", exc)
            stable_label = self.smoother.update(None)
            sentence = self.sentence_constructor.update(stable_label)
            return InferenceResult(
                raw_label=None,
                stable_label=stable_label,
                confidence=0.0,
                accepted=False,
                sentence=sentence,
                bounding_box=bounding_box,
                mode=self.mode,
            )

        accepted = confidence >= self.config.confidence_threshold
        stable_label = self.smoother.update(raw_label if accepted else None)
        sentence = self.sentence_constructor.update(stable_label)

        return InferenceResult(
            raw_label=raw_label,
            stable_label=stable_label,
            confidence=confidence,
            accepted=accepted,
            sentence=sentence,
            bounding_box=bounding_box,
            mode=self.mode,
        )

    def draw_result(
        self,
        frame: np.ndarray,
        result: InferenceResult,
        fps: float,
    ) -> np.ndarray:
        """Overlay inference diagnostics and the built sentence on a frame."""
        output = frame.copy()
        label = result.stable_label or "No stable sign"
        status = "accepted" if result.accepted else "ignored"
        info_lines = [
            f"Mode: {result.mode}",
            f"Label: {label}",
            f"Confidence: {result.confidence:.2f} ({status})",
            f"FPS: {fps:.1f}",
            f"Sentence: {result.sentence or '-'}",
        ]

        if result.bounding_box is not None:
            x, y, width, height = result.bounding_box
            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2,
            )

        for index, line in enumerate(info_lines):
            cv2.putText(
                output,
                line,
                (10, 30 + (index * 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            output,
            "Controls: q=quit, c=clear, b=backspace",
            (10, output.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        return output

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
