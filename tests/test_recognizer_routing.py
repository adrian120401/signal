from __future__ import annotations

import numpy as np

from app.config import AppConfig
from app.domain.models import DetectedHand, GesturePrediction
from app.recognition.gesture_recognizer import GestureRecognizerPipeline


class SequenceDetector:
    def __init__(self, frames: list[list[DetectedHand]]) -> None:
        self.frames = iter(frames)

    def detect(self, frame, timestamp_ms):
        return next(self.frames)

    def close(self):
        pass


class FixedClassifier:
    def __init__(self, prediction: GesturePrediction) -> None:
        self.prediction = prediction

    def predict(self, features):
        return self.prediction


def shifted_hand(hand: DetectedHand, offset: float) -> DetectedHand:
    shift = np.array([offset, 0.0, 0.0], dtype=np.float32)
    return DetectedHand(hand.landmarks + shift, hand.world_landmarks + shift, hand.handedness, hand.handedness_score)


def test_motion_routes_to_dynamic_even_with_lower_confidence(tmp_path, synthetic_hand) -> None:
    config = AppConfig(dynamic_buffer_frames=6, confirmation_frames=3, dynamic_motion_threshold=0.1)
    frames = [[shifted_hand(synthetic_hand, index * 0.2)] for index in range(6)]
    frames.extend([[shifted_hand(synthetic_hand, 1.0)] for _ in range(4)])
    pipeline = GestureRecognizerPipeline(SequenceDetector(frames), config, tmp_path)
    pipeline.static_classifier = FixedClassifier(GesturePrediction("5", 0.99, source="static-local"))
    pipeline.dynamic_classifier = FixedClassifier(GesturePrediction("hola", 0.55, source="dynamic-local"))

    results = [pipeline.recognize(index, np.zeros((1, 1, 3)), index) for index in range(10)]

    assert [result.prediction.label for result in results[5:8]] == ["hola", "hola", "hola"]
    assert results[-1].prediction and results[-1].prediction.label == "5"


def test_stable_hands_continue_to_use_static_classifier(tmp_path, synthetic_hand) -> None:
    config = AppConfig(dynamic_buffer_frames=6, confirmation_frames=3, dynamic_motion_threshold=0.1)
    frames = [[synthetic_hand] for _ in range(8)]
    pipeline = GestureRecognizerPipeline(SequenceDetector(frames), config, tmp_path)
    pipeline.static_classifier = FixedClassifier(GesturePrediction("3", 0.9, source="static-local"))
    pipeline.dynamic_classifier = FixedClassifier(GesturePrediction("hola", 0.9, source="dynamic-local"))

    results = [pipeline.recognize(index, np.zeros((1, 1, 3)), index) for index in range(8)]

    assert all(result.prediction and result.prediction.label == "3" for result in results)
