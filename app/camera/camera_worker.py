from __future__ import annotations

import logging
import time

import cv2
from PySide6.QtCore import QThread, Signal

from app.camera.camera_service import CameraService
from app.config import AppConfig
from app.domain.models import FramePacket

logger = logging.getLogger(__name__)


class CameraWorker(QThread):
    frame_ready = Signal(object)
    camera_error = Signal(str)
    camera_started = Signal()
    fps_updated = Signal(float)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._running = False
        self._capture = None
        self._camera_index = config.camera_index

    def set_camera(self, index: int) -> None:
        self._camera_index = index
        if self.isRunning():
            self.stop()
            self.wait(2000)
            self.start()

    def run(self) -> None:
        self._running = True
        self._capture = CameraService.open(self._camera_index, self.config.camera_width, self.config.camera_height, self.config.target_fps)
        if self._capture is None:
            self.camera_error.emit("No se pudo abrir la cámara. Puede estar ocupada o sin permisos.")
            return
        self.camera_started.emit()
        frame_id = 0
        count = 0
        started = time.monotonic()
        while self._running and not self.isInterruptionRequested():
            ok, frame = self._capture.read()
            if not ok or frame is None or frame.size == 0:
                self.camera_error.emit("La cámara entregó un frame inválido.")
                time.sleep(0.05)
                continue
            if self.config.mirror_video:
                frame = cv2.flip(frame, 1)
            timestamp_ms = time.monotonic_ns() // 1_000_000
            self.frame_ready.emit(FramePacket(frame_id, timestamp_ms, frame))
            frame_id += 1
            count += 1
            elapsed = time.monotonic() - started
            if elapsed >= 1.0:
                self.fps_updated.emit(count / elapsed)
                count = 0
                started = time.monotonic()
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def stop(self) -> None:
        self._running = False
        self.requestInterruption()

