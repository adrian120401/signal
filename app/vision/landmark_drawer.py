from __future__ import annotations

import cv2
import numpy as np

from app.domain.models import DetectedHand


CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def draw_hands(frame: np.ndarray, hands: list[DetectedHand]) -> np.ndarray:
    height, width = frame.shape[:2]
    for hand in hands:
        color = (255, 190, 68) if hand.handedness.lower().startswith("left") else (87, 226, 170)
        points = [(int(p[0] * width), int(p[1] * height)) for p in hand.landmarks]
        for start, end in CONNECTIONS:
            cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 4, (244, 248, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 6, color, 1, cv2.LINE_AA)
    return frame

