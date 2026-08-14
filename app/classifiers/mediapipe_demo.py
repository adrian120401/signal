from __future__ import annotations

from pathlib import Path

import numpy as np

from app.config import AppConfig
from app.domain.models import DetectedHand, GesturePrediction


class MediaPipeDemoRecognizer:
    def __init__(self, model: Path, config: AppConfig) -> None:
        if not model.exists():
            raise FileNotFoundError(f"Falta el modelo de gestos: {model}")
        import mediapipe as mp

        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._mp = mp
        self._recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)

    def recognize(self, bgr: np.ndarray, timestamp_ms: int) -> tuple[list[DetectedHand], GesturePrediction | None]:
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._recognizer.recognize_for_video(image, timestamp_ms)
        hands: list[DetectedHand] = []
        best: GesturePrediction | None = None
        for index, landmarks in enumerate(result.hand_landmarks):
            side = result.handedness[index][0]
            world = result.hand_world_landmarks[index]
            hands.append(DetectedHand(
                np.array([[p.x, p.y, p.z] for p in landmarks]),
                np.array([[p.x, p.y, p.z] for p in world]),
                side.category_name or "Unknown",
                float(side.score or 0.0),
            ))
            if result.gestures[index]:
                category = result.gestures[index][0]
                if category.category_name != "None":
                    candidate = GesturePrediction(category.category_name, float(category.score or 0.0), source="mediapipe-demo")
                    if best is None or candidate.confidence > best.confidence:
                        best = candidate
        return hands, best

    def close(self) -> None:
        self._recognizer.close()

