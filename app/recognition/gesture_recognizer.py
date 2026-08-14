from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from app.classifiers.model_loader import load_classifier
from app.config import AppConfig
from app.domain.models import GesturePrediction, RecognitionResult
from app.vision.feature_extractor import DynamicFeatureExtractor, StaticFeatureExtractor
from app.vision.hand_detector import MediaPipeHandDetector


class GestureRecognizerPipeline:
    def __init__(self, detector: MediaPipeHandDetector, config: AppConfig, model_dir: Path) -> None:
        self.detector = detector
        self.static_features = StaticFeatureExtractor(max_hands=config.max_hands)
        self.dynamic_features = DynamicFeatureExtractor(config.dynamic_buffer_frames, config.max_hands)
        self.static_classifier = load_classifier(model_dir / "static_model.joblib", self.static_features.FEATURE_VERSION)
        self.dynamic_classifier = load_classifier(model_dir / "dynamic_model.joblib", self.dynamic_features.FEATURE_VERSION, dynamic=True)
        self.has_classifier = self.static_classifier is not None or self.dynamic_classifier is not None
        self.sequence: deque = deque(maxlen=config.dynamic_buffer_frames)
        self.dynamic_motion_threshold = config.dynamic_motion_threshold
        self.dynamic_confirmation_frames = config.confirmation_frames
        self._cached_dynamic_prediction: GesturePrediction | None = None
        self._cached_dynamic_frames = 0

    def recognize(self, frame_id: int, bgr, timestamp_ms: int) -> RecognitionResult:
        hands = self.detector.detect(bgr, timestamp_ms)
        if not hands:
            self.sequence.clear()
            self._cached_dynamic_prediction = None
            self._cached_dynamic_frames = 0
            return RecognitionResult(frame_id, timestamp_ms, [])

        if self._cached_dynamic_prediction is not None and self._cached_dynamic_frames > 0:
            prediction = self._cached_dynamic_prediction
            self._cached_dynamic_frames -= 1
            if self._cached_dynamic_frames == 0:
                self._cached_dynamic_prediction = None
            return RecognitionResult(frame_id, timestamp_ms, hands, prediction)

        self.sequence.append(hands)
        static_prediction = self.static_classifier.predict(self.static_features.extract(hands)) if self.static_classifier else None
        if self.dynamic_classifier and len(self.sequence) == self.sequence.maxlen:
            if self._motion_score(list(self.sequence)) >= self.dynamic_motion_threshold:
                prediction = self.dynamic_classifier.predict(self.dynamic_features.extract(list(self.sequence)))
                self.sequence.clear()
                self._cached_dynamic_prediction = prediction
                self._cached_dynamic_frames = max(0, self.dynamic_confirmation_frames - 1)
                return RecognitionResult(frame_id, timestamp_ms, hands, prediction)
            return RecognitionResult(frame_id, timestamp_ms, hands, static_prediction)

        moving = len(self.sequence) >= 2 and self._motion_score(list(self.sequence)) >= self.dynamic_motion_threshold
        prediction = None if self.dynamic_classifier and moving else static_prediction
        return RecognitionResult(frame_id, timestamp_ms, hands, prediction)

    def _motion_score(self, sequence: list[list]) -> float:
        if len(sequence) < 2:
            return 0.0
        frames = np.stack([self.dynamic_features.frame_features(hands) for hands in sequence])
        return float(np.mean(np.linalg.norm(np.diff(frames, axis=0), axis=1)))

    def close(self) -> None:
        self.detector.close()
