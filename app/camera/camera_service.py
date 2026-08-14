from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2


@dataclass(frozen=True, slots=True)
class CameraInfo:
    index: int
    name: str


class CameraService:
    @staticmethod
    def backend_candidates() -> list[int]:
        if sys.platform == "win32":
            return [cv2.CAP_MSMF, cv2.CAP_DSHOW]
        return [cv2.CAP_ANY]

    @classmethod
    def open(cls, index: int, width: int, height: int, fps: int):
        for backend in cls.backend_candidates():
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, fps)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return capture
            capture.release()
        return None

    @classmethod
    def enumerate(cls, max_index: int = 5) -> list[CameraInfo]:
        cameras: list[CameraInfo] = []
        for index in range(max_index):
            capture = cls.open(index, 320, 240, 15)
            if capture is not None:
                cameras.append(CameraInfo(index, f"Cámara {index + 1}"))
                capture.release()
        return cameras

