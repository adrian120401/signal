from __future__ import annotations

import logging
from queue import Empty, Queue

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class SpeechService(QThread):
    speech_error = Signal(str)

    def __init__(self, language: str = "es-UY", parent=None) -> None:
        super().__init__(parent)
        self.language = language.lower()
        self._queue: Queue[str | None] = Queue()

    def speak(self, text: str) -> None:
        if text.strip():
            if not self.isRunning():
                self.start()
            self._queue.put(text.strip())

    def run(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []
            preferred = None
            for voice in voices:
                languages = " ".join(str(item) for item in getattr(voice, "languages", []))
                if "es" in languages.lower() or "spanish" in voice.name.lower():
                    preferred = voice.id
                    break
            if preferred:
                engine.setProperty("voice", preferred)
            while not self.isInterruptionRequested():
                try:
                    text = self._queue.get(timeout=0.25)
                except Empty:
                    continue
                if text is None:
                    break
                engine.say(text)
                engine.runAndWait()
            engine.stop()
        except Exception as exc:
            logger.exception("Falló texto a voz")
            self.speech_error.emit(f"No fue posible reproducir la frase: {exc}")

    def stop(self) -> None:
        self.requestInterruption()
        self._queue.put(None)

