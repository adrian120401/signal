from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from app.classifiers.mediapipe_demo import MediaPipeDemoRecognizer
from app.config import AppConfig
from app.domain.models import FramePacket, RecognitionResult
from app.paths import resolve_model, writable_model_dir
from app.recognition.gesture_recognizer import GestureRecognizerPipeline
from app.vision.hand_detector import MediaPipeHandDetector

logger = logging.getLogger(__name__)


class InferenceWorker(QObject):
    result_ready = Signal(object)
    ready = Signal()
    error = Signal(str)
    warning = Signal(str)
    stopped = Signal()

    def __init__(self, config: AppConfig, mode: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.mode = mode or config.recognition_mode
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._backend = None
        self._timer: QTimer | None = None
        self._last_timestamp = -1

    def submit_frame(self, packet: FramePacket) -> None:
        if packet.frame_id % max(1, self.config.inference_every_n_frames):
            return
        with self._lock:
            self._latest = packet

    @Slot()
    def start(self) -> None:
        try:
            if self.mode == "demo":
                self._backend = MediaPipeDemoRecognizer(resolve_model("gesture_recognizer.task"), self.config)
            else:
                detector = MediaPipeHandDetector(resolve_model("hand_landmarker.task"), self.config)
                self._backend = GestureRecognizerPipeline(detector, self.config, writable_model_dir())
                if not self._backend.has_classifier:
                    self.warning.emit("Modelo LSU no entrenado. Usá la sección Entrenamiento para crear muestras y entrenar un clasificador local.")
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._process_latest)
            self._timer.start(max(1, int(1000 / self.config.target_fps)))
            self.ready.emit()
        except Exception as exc:
            logger.exception("No se pudo iniciar la inferencia")
            self.error.emit(str(exc))

    @Slot()
    def _process_latest(self) -> None:
        with self._lock:
            packet, self._latest = self._latest, None
        if packet is None or self._backend is None:
            return
        timestamp = max(packet.timestamp_ms, self._last_timestamp + 1)
        self._last_timestamp = timestamp
        try:
            if self.mode == "demo":
                hands, prediction = self._backend.recognize(packet.bgr, timestamp)
                result = RecognitionResult(packet.frame_id, timestamp, hands, prediction)
            else:
                result = self._backend.recognize(packet.frame_id, packet.bgr, timestamp)
            self.result_ready.emit(result)
        except Exception as exc:
            logger.exception("Falló la inferencia")
            self.error.emit(f"No se pudo analizar el video: {exc}")

    @Slot()
    def stop(self) -> None:
        if self._timer:
            self._timer.stop()
        if self._backend:
            try:
                self._backend.close()
            except Exception:
                logger.exception("Error cerrando MediaPipe")
        self._backend = None
        self.stopped.emit()
