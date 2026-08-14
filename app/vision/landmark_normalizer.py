from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.models import DetectedHand


@dataclass(slots=True)
class NormalizedHand:
    shape: np.ndarray
    wrist: np.ndarray
    scale: float
    handedness: str


class LandmarkNormalizer:
    """Creates translation, scale and orientation invariant hand coordinates."""

    EPSILON = 1e-6

    def normalize(self, hand: DetectedHand, canonicalize_left: bool = True) -> NormalizedHand:
        points = np.asarray(hand.landmarks, dtype=np.float32)
        wrist = points[0].copy()
        centered = points - wrist
        palm_lengths = np.linalg.norm(centered[[5, 9, 17]], axis=1)
        scale = float(np.median(palm_lengths))
        if not np.isfinite(scale) or scale < self.EPSILON:
            raise ValueError("No se puede normalizar una mano con escala de palma nula")

        y_axis = centered[9] / (np.linalg.norm(centered[9]) + self.EPSILON)
        x_seed = centered[5] - centered[17]
        x_axis = x_seed - np.dot(x_seed, y_axis) * y_axis
        x_axis /= np.linalg.norm(x_axis) + self.EPSILON
        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis) + self.EPSILON
        x_axis = np.cross(y_axis, z_axis)
        basis = np.stack([x_axis, y_axis, z_axis], axis=1)
        local = (centered / scale) @ basis
        if canonicalize_left and hand.handedness.lower().startswith("left"):
            local[:, 0] *= -1.0
        return NormalizedHand(local.astype(np.float32), wrist, scale, hand.handedness)

