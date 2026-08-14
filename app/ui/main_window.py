from __future__ import annotations

import logging

from PySide6.QtCore import QEasingCurve, QMetaObject, QThread, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from app.camera.camera_worker import CameraWorker
from app.config import AppConfig, load_gestures
from app.domain.models import FramePacket, RecognitionResult
from app.recognition.guided_story import GuidedStory
from app.recognition.phrase_builder import PhraseBuilder
from app.recognition.prediction_smoother import PredictionSmoother
from app.speech.speech_service import SpeechService
from app.ui.training_window import TrainingWindow
from app.vision.landmark_drawer import draw_hands
from app.workers import InferenceWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    startup_ready = Signal()

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.gesture_config = load_gestures()
        self.phrase = PhraseBuilder()
        self.smoother = self._new_smoother()
        self.guided_story = GuidedStory()
        self.reel_active = False
        self.latest_result: RecognitionResult | None = None
        self.current_stable_label: str | None = None
        self._inference_warning_text: str | None = None
        self._runtime_started = False
        self.setWindowTitle("SIGNAL — Reconocimiento de señas")
        self.resize(1280, 760)
        self.setMinimumSize(980, 640)
        self._build_ui()
        self.speech = SpeechService(config.tts_language, self)
        self.speech.speech_error.connect(self._show_warning)

    def _new_smoother(self) -> PredictionSmoother:
        return PredictionSmoother(
            self.config.prediction_window,
            self.config.min_prediction_confidence,
            self.config.confirmation_frames,
            self.config.cooldown_seconds,
            source_min_confidence={"dynamic-local": self.config.min_dynamic_prediction_confidence},
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        self.layout_stack = QStackedWidget()
        root_layout.addWidget(self.layout_stack)

        standard_shell = QWidget()
        layout = QHBoxLayout(standard_shell)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(24)

        left = QVBoxLayout()
        toolbar = QHBoxLayout()
        self.camera_state = QLabel("● Preparando cámara")
        self.camera_state.setObjectName("CameraState")
        self.camera_combo = QComboBox()
        for index in range(5):
            self.camera_combo.addItem(f"Cámara {index + 1}", index)
        self.camera_combo.setCurrentIndex(self.config.camera_index)
        self.camera_combo.currentIndexChanged.connect(self._change_camera)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Demo MediaPipe", "demo")
        self.mode_combo.addItem("LSU local", "lsu_local")
        self.mode_combo.setCurrentIndex(0 if self.config.recognition_mode == "demo" else 1)
        self.mode_combo.currentIndexChanged.connect(self._change_mode)
        toolbar.addWidget(self.camera_state)
        self.reel_button = QPushButton("Modo Reel")
        self.reel_button.setObjectName("ReelButton")
        self.reel_button.setCheckable(True)
        self.reel_button.toggled.connect(self._toggle_reel_mode)
        toolbar.addWidget(self.reel_button)
        toolbar.addStretch()
        toolbar.addWidget(self.mode_combo)
        toolbar.addWidget(self.camera_combo)
        self.video = QLabel("Esperando video…")
        self.video.setObjectName("VideoSurface")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.fps_label = QLabel("0 FPS")
        self.fps_label.setObjectName("FpsBadge")
        left.addLayout(toolbar)
        left.addWidget(self.video, 1)
        left.addWidget(self.fps_label, alignment=Qt.AlignRight)

        panel = QWidget()
        panel.setObjectName("SidePanel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(28, 28, 28, 28)
        right.setSpacing(13)
        eyebrow = QLabel("SIGNAL / LOCAL AI")
        eyebrow.setObjectName("Eyebrow")
        self.panel_title = QLabel("Reconocimiento\nde señas")
        self.panel_title.setObjectName("PanelTitle")
        self.dataset_label = QLabel()
        self.dataset_label.setObjectName("DatasetBadge")
        self.status_label = QLabel("Cargando modelo…")
        self.status_label.setObjectName("StatusLabel")
        self.detected_word = QLabel("—")
        self.detected_word.setObjectName("DetectedWord")
        self.detected_word.setWordWrap(True)
        confidence_row = QHBoxLayout()
        confidence_row.addWidget(QLabel("Confianza"))
        self.confidence_text = QLabel("0%")
        confidence_row.addStretch()
        confidence_row.addWidget(self.confidence_text)
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setTextVisible(False)
        phrase_title = QLabel("FRASE / SECUENCIA DE GLOSAS")
        phrase_title.setObjectName("Eyebrow")
        self.phrase_label = QLabel("Tu frase aparecerá acá")
        self.phrase_label.setObjectName("Phrase")
        self.phrase_label.setWordWrap(True)
        buttons = QHBoxLayout()
        for text, callback in (("Agregar", self._add_word), ("Eliminar", self._remove_word), ("Limpiar", self._clear_phrase)):
            button = QPushButton(text)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        actions = QHBoxLayout()
        copy_button = QPushButton("Copiar")
        copy_button.clicked.connect(self._copy_phrase)
        speak_button = QPushButton("Escuchar")
        speak_button.setObjectName("PrimaryButton")
        speak_button.clicked.connect(self._speak_phrase)
        actions.addWidget(copy_button)
        actions.addWidget(speak_button)
        training_button = QPushButton("Abrir entrenamiento local")
        training_button.clicked.connect(self._open_training)
        options = QHBoxLayout()
        self.auto_checkbox = QCheckBox("Agregar automáticamente")
        self.auto_checkbox.setChecked(self.config.automatic_phrase)
        self.auto_checkbox.toggled.connect(self._set_automatic_phrase)
        self.landmarks_checkbox = QCheckBox("Landmarks")
        self.landmarks_checkbox.setChecked(self.config.show_landmarks)
        self.landmarks_checkbox.toggled.connect(self._set_landmarks)
        options.addWidget(self.auto_checkbox)
        options.addWidget(self.landmarks_checkbox)
        self.hands_label = QLabel("Manos: ninguna")
        self.hands_label.setObjectName("Muted")
        self.vocabulary = QLabel()
        self.vocabulary.setObjectName("Vocabulary")
        self.vocabulary.setWordWrap(True)
        privacy = QLabel("Procesamiento local. El video no se almacena.\nDemostración experimental — vocabulario limitado.")
        privacy.setObjectName("Privacy")
        privacy.setWordWrap(True)
        right.addWidget(eyebrow)
        right.addWidget(self.panel_title)
        right.addWidget(self.dataset_label)
        right.addSpacing(8)
        right.addWidget(self.status_label)
        right.addWidget(self.detected_word)
        right.addLayout(confidence_row)
        right.addWidget(self.confidence_bar)
        right.addSpacing(8)
        right.addWidget(phrase_title)
        right.addWidget(self.phrase_label)
        right.addLayout(buttons)
        right.addLayout(actions)
        right.addWidget(training_button)
        right.addLayout(options)
        right.addWidget(self.hands_label)
        right.addWidget(self.vocabulary)
        right.addStretch()
        right.addWidget(privacy)
        layout.addLayout(left, 7)
        layout.addWidget(panel, 4)

        reel_shell = QWidget()
        reel_shell.setObjectName("ReelStage")
        reel_layout = QHBoxLayout(reel_shell)
        reel_layout.setContentsMargins(24, 20, 24, 20)
        reel_layout.setSpacing(24)

        left_rail = QWidget()
        left_rail.setObjectName("ReelRail")
        left_rail.setFixedWidth(250)
        left_rail_layout = QVBoxLayout(left_rail)
        left_rail_layout.setContentsMargins(22, 24, 22, 24)
        left_rail_layout.setSpacing(12)
        rail_logo = QLabel("SIGNAL")
        rail_logo.setObjectName("ReelRailLogo")
        rail_copy = QLabel("RECONOCIMIENTO LOCAL")
        rail_copy.setObjectName("Eyebrow")
        self.reel_status_label = QLabel("Preparando modelo…")
        self.reel_status_label.setObjectName("ReelStatus")
        self.reel_status_label.setWordWrap(True)
        self.reel_detected_word = QLabel("—")
        self.reel_detected_word.setObjectName("ReelDetectedWord")
        self.reel_detected_word.setWordWrap(True)
        reel_confidence_row = QHBoxLayout()
        reel_confidence_row.addWidget(QLabel("Confianza"))
        self.reel_confidence_text = QLabel("0%")
        reel_confidence_row.addStretch()
        reel_confidence_row.addWidget(self.reel_confidence_text)
        self.reel_confidence_bar = QProgressBar()
        self.reel_confidence_bar.setRange(0, 100)
        self.reel_confidence_bar.setTextVisible(False)
        local_copy = QLabel("Todo el procesamiento ocurre en este equipo. El video no se sube ni se almacena.")
        local_copy.setObjectName("Privacy")
        local_copy.setWordWrap(True)
        left_rail_layout.addWidget(rail_logo)
        left_rail_layout.addWidget(rail_copy)
        left_rail_layout.addSpacing(22)
        left_rail_layout.addWidget(self.reel_status_label)
        left_rail_layout.addWidget(self.reel_detected_word)
        left_rail_layout.addLayout(reel_confidence_row)
        left_rail_layout.addWidget(self.reel_confidence_bar)
        left_rail_layout.addStretch()
        left_rail_layout.addWidget(local_copy)

        self.reel_canvas = QWidget()
        self.reel_canvas.setObjectName("ReelCanvas")
        self.reel_canvas.setFixedSize(405, 720)
        canvas = QVBoxLayout(self.reel_canvas)
        canvas.setContentsMargins(12, 12, 12, 14)
        canvas.setSpacing(7)
        canvas_header = QHBoxLayout()
        canvas_brand = QLabel("SIGNAL")
        canvas_brand.setObjectName("CanvasBrand")
        self.story_kicker = QLabel(f"0 / {self.guided_story.total_steps}")
        self.story_kicker.setObjectName("StoryKicker")
        canvas_header.addWidget(canvas_brand)
        canvas_header.addStretch()
        canvas_header.addWidget(self.story_kicker)
        self.reel_video = QLabel("Esperando video…")
        self.reel_video.setObjectName("ReelVideoSurface")
        self.reel_video.setAlignment(Qt.AlignCenter)
        self.reel_video.setFixedHeight(320)
        self.reel_word = QLabel("—")
        self.reel_word.setObjectName("CanvasDetectedWord")
        self.reel_word.setAlignment(Qt.AlignCenter)
        self.reel_word.setWordWrap(True)
        self.story_prompt = QLabel()
        self.story_prompt.setObjectName("StoryPrompt")
        self.story_prompt.setAlignment(Qt.AlignCenter)
        self.story_prompt.setWordWrap(True)
        self.story_hint = QLabel()
        self.story_hint.setObjectName("StoryHint")
        self.story_hint.setAlignment(Qt.AlignCenter)
        self.story_hint.setWordWrap(True)
        self.story_progress = QProgressBar()
        self.story_progress.setRange(0, self.guided_story.total_steps)
        self.story_progress.setValue(0)
        self.story_progress.setTextVisible(False)
        self.story_transcript = QLabel("Tu recorrido aparecerá acá")
        self.story_transcript.setObjectName("StoryTranscript")
        self.story_transcript.setAlignment(Qt.AlignCenter)
        self.story_transcript.setWordWrap(True)
        self.story_feedback = QLabel("Prepará tus manos frente a la cámara")
        self.story_feedback.setObjectName("StoryFeedback")
        self.story_feedback.setAlignment(Qt.AlignCenter)
        self.story_feedback.setWordWrap(True)
        self.story_cta = QLabel("¿Qué seña debería aprender SIGNAL después?")
        self.story_cta.setObjectName("StoryCta")
        self.story_cta.setAlignment(Qt.AlignCenter)
        self.story_cta.setWordWrap(True)
        self.story_cta.setVisible(False)
        canvas.addLayout(canvas_header)
        canvas.addWidget(self.reel_video)
        canvas.addWidget(self.reel_word)
        canvas.addWidget(self.story_prompt)
        canvas.addWidget(self.story_hint)
        canvas.addWidget(self.story_progress)
        canvas.addWidget(self.story_transcript)
        canvas.addWidget(self.story_feedback)
        canvas.addWidget(self.story_cta)
        canvas.addStretch()

        right_rail = QWidget()
        right_rail.setObjectName("ReelRail")
        right_rail.setFixedWidth(250)
        right_rail_layout = QVBoxLayout(right_rail)
        right_rail_layout.setContentsMargins(22, 24, 22, 24)
        right_rail_layout.setSpacing(12)
        format_title = QLabel("FORMATO DE CAPTURA")
        format_title.setObjectName("Eyebrow")
        format_value = QLabel("9:16")
        format_value.setObjectName("ReelFormat")
        format_copy = QLabel("El marco central mide 405 × 720 px. Grabá o recortá solamente esa área.")
        format_copy.setObjectName("Muted")
        format_copy.setWordWrap(True)
        self.reel_camera_copy = QLabel(f"Cámara: {self.camera_combo.currentText()}")
        self.reel_camera_copy.setObjectName("ReelMeta")
        frame_copy = QLabel("Mantené rostro, torso y manos dentro del cuadro. Usá luz frontal y un fondo simple.")
        frame_copy.setObjectName("Muted")
        frame_copy.setWordWrap(True)
        restart_story = QPushButton("Reiniciar recorrido")
        restart_story.clicked.connect(self._restart_story)
        self.speak_story_button = QPushButton("Escuchar secuencia")
        self.speak_story_button.setObjectName("PrimaryButton")
        self.speak_story_button.setEnabled(False)
        self.speak_story_button.clicked.connect(self._speak_story)
        exit_story = QPushButton("Volver a la app")
        exit_story.clicked.connect(lambda: self.reel_button.setChecked(False))
        right_rail_layout.addWidget(format_title)
        right_rail_layout.addWidget(format_value)
        right_rail_layout.addWidget(format_copy)
        right_rail_layout.addSpacing(16)
        right_rail_layout.addWidget(self.reel_camera_copy)
        right_rail_layout.addWidget(frame_copy)
        right_rail_layout.addStretch()
        right_rail_layout.addWidget(restart_story)
        right_rail_layout.addWidget(self.speak_story_button)
        right_rail_layout.addWidget(exit_story)

        reel_layout.addStretch()
        reel_layout.addWidget(left_rail)
        reel_layout.addWidget(self.reel_canvas, alignment=Qt.AlignCenter)
        reel_layout.addWidget(right_rail)
        reel_layout.addStretch()

        self.layout_stack.addWidget(standard_shell)
        self.layout_stack.addWidget(reel_shell)
        self._update_mode_copy()

    def start_runtime(self) -> None:
        if self._runtime_started:
            return
        self._runtime_started = True
        self._start_inference()
        self.camera = CameraWorker(self.config, self)
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.camera_started.connect(lambda: self.camera_state.setText("● Cámara activa"))
        self.camera.camera_error.connect(self._camera_error)
        self.camera.fps_updated.connect(self._on_fps)
        self.camera.start()

    def _start_inference(self) -> None:
        self._inference_warning_text = None
        self.inference_thread = QThread(self)
        self.inference = InferenceWorker(self.config, self.mode_combo.currentData())
        self.inference.moveToThread(self.inference_thread)
        self.inference_thread.started.connect(self.inference.start)
        self.inference.ready.connect(self._inference_ready)
        self.inference.result_ready.connect(self._on_result)
        self.inference.error.connect(self._inference_error)
        self.inference.warning.connect(self._inference_warning)
        self.inference.stopped.connect(self.inference_thread.quit)
        self.inference_thread.start()

    def _stop_inference(self) -> None:
        if hasattr(self, "inference") and self.inference_thread.isRunning():
            QMetaObject.invokeMethod(self.inference, "stop", Qt.QueuedConnection)
            if not self.inference_thread.wait(3000):
                self.inference_thread.quit()
                self.inference_thread.wait(1000)

    def _inference_ready(self) -> None:
        self._set_status(self._inference_warning_text or "Analizando…")
        self.startup_ready.emit()

    def _on_frame(self, packet: FramePacket) -> None:
        self.inference.submit_frame(packet)
        frame = packet.bgr.copy()
        if self.latest_result and self.config.show_landmarks:
            draw_hands(frame, self.latest_result.hands)
        rgb = frame[:, :, ::-1].copy()
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        self.video.setPixmap(pixmap.scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.reel_video.setPixmap(pixmap.scaled(self.reel_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _on_result(self, result: RecognitionResult) -> None:
        self.latest_result = result
        if not result.hands:
            self._set_status("Sin manos detectadas")
            self.hands_label.setText("Manos: ninguna")
            self.smoother.update(None, False)
            self.current_stable_label = None
            self._set_detected_word("—")
            self._set_confidence(0)
            return
        sides = ["izquierda" if h.handedness.lower().startswith("left") else "derecha" for h in result.hands]
        self.hands_label.setText("Manos: " + " + ".join(sides))
        prediction = result.prediction
        if prediction:
            self._set_confidence(prediction.confidence)
        stable = self.smoother.update(prediction, True)
        if stable is None:
            self._set_status(self._inference_warning_text or "Analizando…")
            return
        self.current_stable_label = stable.label
        display = self._display_for(stable.label)
        self._set_status("Seña confirmada" if stable.newly_confirmed else "Reconocimiento estable")
        self._set_detected_word(display)
        self._set_confidence(stable.confidence)
        if stable.newly_confirmed:
            self._animate_confirmation()
            if self.reel_active:
                self._handle_story_prediction(stable.label)
            elif self.config.automatic_phrase:
                self._add_word()

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.reel_status_label.setText(text)

    def _set_detected_word(self, text: str) -> None:
        self.detected_word.setText(text)
        self.reel_detected_word.setText(text)
        self.reel_word.setText(text)

    def _set_confidence(self, confidence: float) -> None:
        percentage = round(confidence * 100) if confidence <= 1.0 else round(confidence)
        text = f"{percentage}%"
        self.confidence_bar.setValue(percentage)
        self.confidence_text.setText(text)
        self.reel_confidence_bar.setValue(percentage)
        self.reel_confidence_text.setText(text)

    def _display_for(self, label: str, phrase: bool = False) -> str:
        mode = self.mode_combo.currentData()
        for item in self.gesture_config.get("sets", {}).get(mode, {}).get("gestures", []):
            if item.get("id") == label:
                return str(item.get("phrase" if phrase else "display", label))
        return label.replace("_", " ").title()

    def _update_mode_copy(self) -> None:
        mode = self.mode_combo.currentData()
        group = self.gesture_config.get("sets", {}).get(mode, {})
        self.dataset_label.setText(group.get("display_name", mode))
        names = [item.get("display", item.get("id")) for item in group.get("gestures", [])]
        self.vocabulary.setText("Disponibles: " + " · ".join(names))

    def _change_mode(self) -> None:
        self.config.recognition_mode = str(self.mode_combo.currentData())
        self.config.save()
        self._update_mode_copy()
        self.smoother = self._new_smoother()
        self.latest_result = None
        if self._runtime_started:
            self._stop_inference()
            self._start_inference()

    def _change_camera(self) -> None:
        if hasattr(self, "camera"):
            self.config.camera_index = int(self.camera_combo.currentData())
            self.config.save()
            self.camera.set_camera(self.config.camera_index)
        self.reel_camera_copy.setText(f"Cámara: {self.camera_combo.currentText()}")

    def _set_automatic_phrase(self, enabled: bool) -> None:
        self.config.automatic_phrase = enabled
        self.config.save()

    def _set_landmarks(self, enabled: bool) -> None:
        self.config.show_landmarks = enabled
        self.config.save()

    def _toggle_reel_mode(self, enabled: bool) -> None:
        self.reel_active = enabled
        if enabled:
            lsu_index = self.mode_combo.findData("lsu_local")
            if lsu_index >= 0 and self.mode_combo.currentIndex() != lsu_index:
                self.mode_combo.setCurrentIndex(lsu_index)
            self.mode_combo.setEnabled(False)
            self.reel_button.setText("Salir del Modo Reel")
            self.layout_stack.setCurrentIndex(1)
            self.resize(max(self.width(), 1180), max(self.height(), 780))
            self._restart_story()
        else:
            self.mode_combo.setEnabled(True)
            self.reel_button.setText("Modo Reel")
            self.layout_stack.setCurrentIndex(0)

    def _restart_story(self) -> None:
        self.guided_story.reset()
        self.smoother.reset()
        self._refresh_story("Prepará tus manos frente a la cámara")

    def _handle_story_prediction(self, label: str) -> None:
        display = self._display_for(label, phrase=True)
        update = self.guided_story.accept(label, display)
        self._set_status(update.message)
        self._refresh_story(update.message)

    def _refresh_story(self, message: str = "") -> None:
        story = self.guided_story
        total = max(1, story.total_steps)
        self.story_kicker.setText(f"{story.accepted_count} / {total}")
        self.story_progress.setRange(0, total)
        self.story_progress.setValue(story.accepted_count)
        transcript = " · ".join(story.transcript)
        self.story_transcript.setText(transcript or "Tu recorrido aparecerá acá")
        self.story_feedback.setText(message)
        self.speak_story_button.setEnabled(story.completed and bool(story.transcript))
        self.story_cta.setVisible(story.completed)
        step = story.current_step
        if step is not None:
            self.story_prompt.setText(step.prompt)
            self.story_hint.setText(step.hint)
        elif story.declined:
            self.story_prompt.setText("Nos vemos pronto")
            self.story_hint.setText("Cuando quieras, reiniciamos el recorrido")
        else:
            self.story_prompt.setText("¡Listo para grabar!")
            self.story_hint.setText("Todo ocurrió en tu computadora")

    def _speak_story(self) -> None:
        if self.guided_story.transcript:
            self.speech.speak(". ".join(self.guided_story.transcript))

    def _add_word(self) -> None:
        if self.current_stable_label:
            self.phrase.add(self._display_for(self.current_stable_label, phrase=True))
            self._refresh_phrase()

    def _remove_word(self) -> None:
        self.phrase.remove_last()
        self._refresh_phrase()

    def _clear_phrase(self) -> None:
        self.phrase.clear()
        self._refresh_phrase()

    def _refresh_phrase(self) -> None:
        self.phrase_label.setText(self.phrase.text or "Tu frase aparecerá acá")

    def _copy_phrase(self) -> None:
        QGuiApplication.clipboard().setText(self.phrase.text)

    def _speak_phrase(self) -> None:
        if self.phrase.text:
            self.speech.speak(self.phrase.text)

    def _animate_confirmation(self) -> None:
        target = self.reel_word if self.reel_active else self.detected_word
        effect = QGraphicsDropShadowEffect(target)
        effect.setColor(QColor("#4FE0B5"))
        effect.setOffset(0, 0)
        target.setGraphicsEffect(effect)
        animation = QVariantAnimation(self)
        animation.setDuration(550)
        animation.setStartValue(4.0)
        animation.setKeyValueAt(0.45, 34.0)
        animation.setEndValue(4.0)
        animation.setEasingCurve(QEasingCurve.OutCubic)
        animation.valueChanged.connect(effect.setBlurRadius)
        animation.finished.connect(lambda: target.setGraphicsEffect(None))
        animation.start()
        self._confirmation_animation = animation

    def _open_training(self) -> None:
        self.camera.stop()
        self.camera.wait(2500)
        self._stop_inference()
        dialog = TrainingWindow(self.config, self)
        dialog.finished.connect(self._restart_after_training)
        dialog.open()
        self._training_dialog = dialog

    def _restart_after_training(self) -> None:
        self._start_inference()
        self.camera = CameraWorker(self.config, self)
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.camera_started.connect(lambda: self.camera_state.setText("● Cámara activa"))
        self.camera.camera_error.connect(self._camera_error)
        self.camera.fps_updated.connect(self._on_fps)
        self.camera.start()

    def _camera_error(self, text: str) -> None:
        self.camera_state.setText("● Cámara no disponible")
        self.video.setText(text + "\nVerificá permisos o elegí otra cámara.")
        self.reel_video.setText(text + "\nVerificá permisos o elegí otra cámara.")
        self.startup_ready.emit()

    def _on_fps(self, fps: float) -> None:
        self.fps_label.setText(f"{fps:.0f} FPS")
        if fps < 15:
            self.camera_state.setText("● Rendimiento limitado")
        else:
            self.camera_state.setText("● Cámara activa")

    def _inference_error(self, text: str) -> None:
        self._set_status("Modelo no disponible")
        self._show_warning(text + "\n\nEjecutá: python -m scripts.download_models")
        self.startup_ready.emit()

    def _inference_warning(self, text: str) -> None:
        self._inference_warning_text = text
        self._set_status(text)

    def _show_warning(self, text: str) -> None:
        QMessageBox.warning(self, "SIGNAL", text)

    def closeEvent(self, event) -> None:
        if hasattr(self, "camera"):
            self.camera.stop()
            self.camera.wait(3000)
        self._stop_inference()
        self.speech.stop()
        self.speech.wait(2000)
        event.accept()
