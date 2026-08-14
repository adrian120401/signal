from __future__ import annotations

import os
import sys

from PySide6.QtCore import QFile, QTextStream
from PySide6.QtWidgets import QApplication

from app.config import AppConfig
from app.logging_config import configure_logging
from app.paths import resource_path
from app.ui.main_window import MainWindow
from app.ui.splash_window import SplashWindow


def load_stylesheet() -> str:
    path = resource_path("style.qss")
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    config = AppConfig.load()
    configure_logging(config.show_debug)
    app = QApplication(sys.argv)
    app.setApplicationName("SIGNAL")
    app.setOrganizationName("Local Demo")
    app.setStyleSheet(load_stylesheet())
    splash = SplashWindow()
    splash.show()
    window = MainWindow(config)

    def reveal() -> None:
        if not window.isVisible():
            splash.close()
            window.show()

    window.startup_ready.connect(reveal)
    window.start_runtime()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
