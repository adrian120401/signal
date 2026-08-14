from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


@dataclass(slots=True)
class FramePacket:
    frame_id: int
    timestamp_ms: int
    bgr: np.ndarray


@dataclass(slots=True)
class DetectedHand:
    landmarks: np.ndarray
    world_landmarks: np.ndarray
    handedness: str
    handedness_score: float

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=np.float32).reshape(21, 3)
        self.world_landmarks = np.asarray(self.world_landmarks, dtype=np.float32).reshape(21, 3)


@dataclass(slots=True, frozen=True)
class GesturePrediction:
    label: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)
    source: str = "unknown"


@dataclass(slots=True, frozen=True)
class StablePrediction:
    label: str
    confidence: float
    confirmed_at: float
    newly_confirmed: bool


@dataclass(slots=True)
class RecognitionResult:
    frame_id: int
    timestamp_ms: int
    hands: list[DetectedHand]
    prediction: GesturePrediction | None = None
    error: str | None = None

