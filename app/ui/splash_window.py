from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget


class SplashWindow(QWidget):
    def __init__(self) -> None:
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setFixedSize(520, 280)
        self.setObjectName("Splash")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(52, 48, 52, 42)
        layout.setSpacing(18)
        logo = QLabel("SIGNAL")
        logo.setObjectName("SplashLogo")
        title = QLabel("Reconocimiento de señas")
        title.setObjectName("SplashTitle")
        self.status = QLabel("Preparando modelos locales…")
        self.status.setObjectName("Muted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        layout.addStretch()
        layout.addWidget(logo, alignment=Qt.AlignCenter)
        layout.addWidget(title, alignment=Qt.AlignCenter)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addStretch()

    def set_status(self, text: str) -> None:
        self.status.setText(text)

