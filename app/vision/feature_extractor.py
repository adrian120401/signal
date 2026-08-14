from __future__ import annotations

import numpy as np

from app.domain.models import DetectedHand
from app.vision.landmark_normalizer import LandmarkNormalizer


class StaticFeatureExtractor:
    FEATURE_VERSION = "static-v1"

    def __init__(self, normalizer: LandmarkNormalizer | None = None, max_hands: int = 2) -> None:
        self.normalizer = normalizer or LandmarkNormalizer()
        self.max_hands = max_hands

    @property
    def feature_size(self) -> int:
        return self.max_hands * (21 * 3 + 3)

    def extract(self, hands: list[DetectedHand]) -> np.ndarray:
        ordered = sorted(hands, key=lambda hand: 0 if hand.handedness.lower().startswith("left") else 1)
        chunks: list[np.ndarray] = []
        for hand in ordered[: self.max_hands]:
            normalized = self.normalizer.normalize(hand)
            side = -1.0 if hand.handedness.lower().startswith("left") else 1.0
            metadata = np.array([1.0, side, hand.handedness_score], dtype=np.float32)
            chunks.append(np.concatenate([normalized.shape.reshape(-1), metadata]))
        empty = np.zeros(21 * 3 + 3, dtype=np.float32)
        while len(chunks) < self.max_hands:
            chunks.append(empty.copy())
        return np.concatenate(chunks).astype(np.float32)


class DynamicFeatureExtractor:
    FEATURE_VERSION = "dynamic-v1"

    def __init__(self, target_frames: int = 30, max_hands: int = 2) -> None:
        self.target_frames = target_frames
        self.max_hands = max_hands
        self.static = StaticFeatureExtractor(max_hands=max_hands)

    @property
    def per_frame_size(self) -> int:
        return self.static.feature_size + self.max_hands * 5

    def frame_features(self, hands: list[DetectedHand]) -> np.ndarray:
        base = self.static.extract(hands)
        ordered = sorted(hands, key=lambda hand: 0 if hand.handedness.lower().startswith("left") else 1)
        global_features: list[float] = []
        for hand in ordered[: self.max_hands]:
            normalized = self.static.normalizer.normalize(hand)
            global_features.extend([float(normalized.wrist[0]), float(normalized.wrist[1]), float(normalized.wrist[2]), normalized.scale, 1.0])
        while len(global_features) < self.max_hands * 5:
            global_features.extend([0.0] * 5)
        return np.concatenate([base, np.asarray(global_features, dtype=np.float32)])

    def extract(self, sequence: list[list[DetectedHand]]) -> np.ndarray:
        if not sequence:
            raise ValueError("La secuencia temporal está vacía")
        frames = np.stack([self.frame_features(hands) for hands in sequence])
        source_x = np.linspace(0.0, 1.0, len(frames))
        target_x = np.linspace(0.0, 1.0, self.target_frames)
        resampled = np.stack([np.interp(target_x, source_x, frames[:, column]) for column in range(frames.shape[1])], axis=1)
        velocity = np.diff(resampled, axis=0, prepend=resampled[:1])
        return np.concatenate([resampled.reshape(-1), velocity.reshape(-1)]).astype(np.float32)

