from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.config import AppConfig
from app.domain.models import DetectedHand

logger = logging.getLogger(__name__)


class MediaPipeHandDetector:
    def __init__(self, model: Path, config: AppConfig) -> None:
        if not model.exists():
            raise FileNotFoundError(f"Falta el modelo de manos: {model}")
        import mediapipe as mp

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr: np.ndarray, timestamp_ms: int) -> list[DetectedHand]:
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands: list[DetectedHand] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[index][0]
            world = result.hand_world_landmarks[index]
            hands.append(DetectedHand(
                landmarks=np.array([[p.x, p.y, p.z] for p in landmarks]),
                world_landmarks=np.array([[p.x, p.y, p.z] for p in world]),
                handedness=handedness.category_name or "Unknown",
                handedness_score=float(handedness.score or 0.0),
            ))
        return hands

    def close(self) -> None:
        self._landmarker.close()

