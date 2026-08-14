from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from app.config import AppConfig
from app.ui.main_window import MainWindow


def test_reel_mode_selects_lsu_and_completes_the_story(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    window = MainWindow(AppConfig(recognition_mode="demo"))

    window.reel_button.setChecked(True)

    assert window.reel_active
    assert window.mode_combo.currentData() == "lsu_local"
    assert not window.mode_combo.isEnabled()
    assert window.layout_stack.currentIndex() == 1
    assert window.reel_canvas.width() == 405
    assert window.reel_canvas.height() == 720
    assert all("Modo Reel guiado" not in label.text() for label in window.reel_canvas.findChildren(QLabel))
    assert window.story_prompt.text() == "Saludá a SIGNAL"

    for label in ("hola", "si", "1", "2", "3", "4", "5", "gracias"):
        window._handle_story_prediction(label)

    assert window.guided_story.completed
    assert window.story_progress.value() == 8
    assert window.story_transcript.text() == "Hola · Sí · 1 · 2 · 3 · 4 · 5 · Gracias"
    assert window.speak_story_button.isEnabled()
    assert not window.story_cta.isHidden()

    window.reel_button.setChecked(False)
    assert not window.reel_active
    assert window.mode_combo.isEnabled()
    assert window.layout_stack.currentIndex() == 0
    window.deleteLater()
    app.processEvents()
