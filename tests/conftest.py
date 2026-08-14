from __future__ import annotations

import numpy as np
import pytest

from app.domain.models import DetectedHand


@pytest.fixture
def synthetic_hand() -> DetectedHand:
    points = np.zeros((21, 3), dtype=np.float32)
    points[0] = [0.5, 0.8, 0.0]
    finger_bases = {1: (0.40, 0.72), 5: (0.44, 0.64), 9: (0.50, 0.60), 13: (0.56, 0.64), 17: (0.61, 0.69)}
    for base, (x, y) in finger_bases.items():
        length = 4 if base != 1 else 4
        for offset in range(length):
            index = base + offset
            if index < 21:
                points[index] = [x, y - offset * 0.055, offset * 0.004]
    return DetectedHand(points, points.copy(), "Right", 0.99)
