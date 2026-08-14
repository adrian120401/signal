from __future__ import annotations

import numpy as np

from app.config import AppConfig
from app.recognition.gesture_recognizer import GestureRecognizerPipeline


class FakeDetector:
    def detect(self, frame, timestamp_ms):
        return []

    def close(self):
        pass


def test_pipeline_handles_frame_without_hands(tmp_path) -> None:
    pipeline = GestureRecognizerPipeline(FakeDetector(), AppConfig(), tmp_path)
    result = pipeline.recognize(1, np.zeros((480, 640, 3), dtype=np.uint8), 100)
    assert result.hands == []
    assert result.prediction is None
    pipeline.close()
