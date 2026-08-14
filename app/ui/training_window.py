from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from app.camera.camera_worker import CameraWorker
from app.config import AppConfig, load_gestures
from app.domain.models import FramePacket, RecognitionResult
from app.paths import dataset_dir
from app.vision.landmark_drawer import draw_hands
from app.vision.landmark_normalizer import LandmarkNormalizer
from app.workers import InferenceWorker


class TrainingWindow(QDialog):
    closed = Signal()

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Entrenamiento local")
        self.resize(1080, 700)
        self.setModal(True)
        self.session_id = uuid.uuid4().hex
        self.normalizer = LandmarkNormalizer()
        self.latest_result: RecognitionResult | None = None
        self.latest_frame: FramePacket | None = None
        self.capturing = False
        self.countdown_value = 0
        self.sample_count = 0
        self.sequence_frames: list[dict] = []
        self._build_ui()
        self._start_runtime()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(24)
        self.video = QLabel("Iniciando cámara…")
        self.video.setMinimumSize(660, 500)
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setObjectName("VideoSurface")
        root.addWidget(self.video, 3)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        title = QLabel("Entrenamiento")
        title.setObjectName("PanelTitle")
        subtitle = QLabel("Los landmarks se guardan localmente. Las imágenes están desactivadas por defecto.")
        subtitle.setWordWrap(True)
        subtitle.setObjectName("Muted")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        form = QFormLayout()
        self.label_combo = QComboBox()
        gestures = load_gestures().get("sets", {}).get("lsu_local", {}).get("gestures", [])
        self.gestures_by_id = {gesture["id"]: gesture for gesture in gestures}
        for gesture in gestures:
            self.label_combo.addItem(gesture["display"], gesture["id"])
        self.type_combo = QComboBox()
        self.type_combo.addItem("Dinámica (secuencia)", "dynamic")
        self.type_combo.addItem("Estática (postura)", "static")
        self.type_combo.setEnabled(False)
        self.type_combo.setToolTip("El tipo de captura está definido por la etiqueta seleccionada")
        self.target = QSpinBox()
        self.target.setRange(1, 500)
        self.target.setValue(self.config.dynamic_sequences_per_session)
        self.type_combo.currentIndexChanged.connect(self._update_target)
        self.label_combo.currentIndexChanged.connect(self._update_sample_type)
        self.debug_images = QCheckBox("Guardar imágenes para debugging")
        form.addRow("Etiqueta", self.label_combo)
        form.addRow("Tipo", self.type_combo)
        form.addRow("Muestras objetivo", self.target)
        form.addRow("Privacidad", self.debug_images)
        layout.addLayout(form)
        self.countdown = QLabel("Listo")
        self.countdown.setAlignment(Qt.AlignCenter)
        self.countdown.setObjectName("DetectedWord")
        self.progress = QProgressBar()
        self.progress.setRange(0, self.target.value())
        self.capture_button = QPushButton("Iniciar cuenta regresiva")
        self.capture_button.setObjectName("PrimaryButton")
        self.capture_button.clicked.connect(self._begin_countdown)
        self.status = QLabel(f"Sesión {self.session_id[:8]} · 0 muestras")
        self.status.setObjectName("Muted")
        layout.addStretch()
        layout.addWidget(self.countdown)
        layout.addWidget(self.progress)
        layout.addWidget(self.capture_button)
        layout.addWidget(self.status)
        layout.addStretch()
        root.addWidget(panel, 2)
        self._update_sample_type()

    def _start_runtime(self) -> None:
        self.inference_thread = QThread(self)
        self.inference = InferenceWorker(self.config, mode="lsu_local")
        self.inference.moveToThread(self.inference_thread)
        self.inference_thread.started.connect(self.inference.start)
        self.inference.result_ready.connect(self._on_result)
        self.inference.error.connect(lambda text: self.status.setText(text))
        self.inference.warning.connect(lambda text: self.status.setText("Detector listo · el clasificador se entrenará después de recolectar"))
        self.inference.stopped.connect(self.inference_thread.quit)
        self.inference_thread.start()
        self.camera = CameraWorker(self.config, self)
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.camera_error.connect(lambda text: self.status.setText(text))
        self.camera.start()

    def _on_frame(self, packet: FramePacket) -> None:
        self.latest_frame = packet
        self.inference.submit_frame(packet)
        frame = packet.bgr.copy()
        if self.latest_result and self.config.show_landmarks:
            draw_hands(frame, self.latest_result.hands)
        rgb = frame[:, :, ::-1].copy()
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _on_result(self, result: RecognitionResult) -> None:
        self.latest_result = result
        if not self.capturing or not result.hands:
            return
        frame_data = {
            "timestamp_ms": result.timestamp_ms,
            "hands": self._serialize_hands(result),
        }
        if self.type_combo.currentData() == "static":
            self._write_sample({"frames": [frame_data]})
            self._increment_sample()
        else:
            self.sequence_frames.append(frame_data)
            if len(self.sequence_frames) >= self.config.dynamic_buffer_frames:
                self._write_sample({"frames": self.sequence_frames})
                self.sequence_frames = []
                self._increment_sample()
                if self.capturing:
                    self.capturing = False
                    self.countdown.setText("Repetí la seña…")
                    QTimer.singleShot(1200, self._resume_sequence)

    def _serialize_hands(self, result: RecognitionResult) -> list[dict]:
        output = []
        for hand in result.hands:
            normalized = self.normalizer.normalize(hand)
            output.append({
                "handedness": hand.handedness,
                "handedness_score": hand.handedness_score,
                "coordinates": normalized.shape.tolist(),
                "wrist": normalized.wrist.tolist(),
                "scale": normalized.scale,
            })
        return output

    def _write_sample(self, payload: dict) -> None:
        label = str(self.label_combo.currentData())
        sample = {
            "schema_version": 1,
            "sample_id": uuid.uuid4().hex,
            "session_id": self.session_id,
            "label": label,
            "sample_type": str(self.type_combo.currentData()),
            "captured_at_unix": time.time(),
            **payload,
        }
        target = dataset_dir() / f"session-{self.session_id}.jsonl"
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if self.debug_images.isChecked() and self.latest_frame is not None:
            import cv2
            image_dir = dataset_dir() / "debug-images" / self.session_id
            image_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_dir / f"{sample['sample_id']}.jpg"), self.latest_frame.bgr)

    def _increment_sample(self) -> None:
        self.sample_count += 1
        self.progress.setValue(self.sample_count)
        self.status.setText(f"Sesión {self.session_id[:8]} · {self.sample_count} muestras")
        if self.sample_count >= self.target.value():
            self.capturing = False
            self.countdown.setText("Completado ✓")
            self.capture_button.setEnabled(True)

    def _resume_sequence(self) -> None:
        if self.sample_count < self.target.value():
            self.countdown.setText("Capturando…")
            self.capturing = True

    def _update_target(self) -> None:
        value = self.config.static_samples_per_session if self.type_combo.currentData() == "static" else self.config.dynamic_sequences_per_session
        self.target.setValue(value)
        self.progress.setRange(0, value)

    def _update_sample_type(self) -> None:
        gesture = self.gestures_by_id.get(str(self.label_combo.currentData()), {})
        sample_type = gesture.get("type", "dynamic")
        index = self.type_combo.findData(sample_type)
        if index >= 0:
            self.type_combo.setCurrentIndex(index)

    def _begin_countdown(self) -> None:
        self.sample_count = 0
        self.sequence_frames = []
        self.progress.setRange(0, self.target.value())
        self.progress.setValue(0)
        self.capture_button.setEnabled(False)
        self.countdown_value = 3
        self.countdown.setText(str(self.countdown_value))
        self.countdown_timer = QTimer(self)
        self.countdown_timer.timeout.connect(self._countdown_tick)
        self.countdown_timer.start(1000)

    def _countdown_tick(self) -> None:
        self.countdown_value -= 1
        if self.countdown_value <= 0:
            self.countdown_timer.stop()
            self.countdown.setText("Capturando…")
            self.capturing = True
        else:
            self.countdown.setText(str(self.countdown_value))

    def closeEvent(self, event) -> None:
        self.capturing = False
        self.camera.stop()
        self.camera.wait(2500)
        from PySide6.QtCore import QMetaObject, Qt as CoreQt
        QMetaObject.invokeMethod(self.inference, "stop", CoreQt.QueuedConnection)
        if not self.inference_thread.wait(2500):
            self.inference_thread.quit()
            self.inference_thread.wait(1000)
        self.closed.emit()
        super().closeEvent(event)
