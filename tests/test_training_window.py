from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.config import AppConfig
from app.ui.training_window import TrainingWindow


def test_dynamic_target_comes_from_the_supplied_config(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TrainingWindow, "_start_runtime", lambda self: None)
    config = AppConfig(dynamic_sequences_per_session=17)

    dialog = TrainingWindow(config)
    dialog.label_combo.setCurrentIndex(dialog.label_combo.findData("hola"))

    assert dialog.target.value() == 17
    dialog.deleteLater()
    app.processEvents()


def test_selecting_a_static_label_sets_static_capture(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TrainingWindow, "_start_runtime", lambda self: None)
    config = AppConfig(static_samples_per_session=61)

    dialog = TrainingWindow(config)
    dialog.label_combo.setCurrentIndex(dialog.label_combo.findData("1"))

    assert dialog.type_combo.currentData() == "static"
    assert dialog.target.value() == 61
    dialog.deleteLater()
    app.processEvents()
