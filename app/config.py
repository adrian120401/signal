from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from app.paths import resource_path, user_data_dir


@dataclass(slots=True)
class AppConfig:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    target_fps: int = 30
    inference_every_n_frames: int = 2
    max_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_prediction_confidence: float = 0.75
    min_dynamic_prediction_confidence: float = 0.45
    dynamic_motion_threshold: float = 0.13
    prediction_window: int = 12
    confirmation_frames: int = 8
    cooldown_seconds: float = 1.5
    dynamic_buffer_frames: int = 30
    automatic_phrase: bool = False
    tts_language: str = "es-UY"
    show_landmarks: bool = True
    show_debug: bool = False
    mirror_video: bool = True
    show_intro: bool = True
    recognition_mode: str = "demo"
    static_samples_per_session: int = 50
    dynamic_sequences_per_session: int = 10
    save_debug_images: bool = False

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        default_path = resource_path("defaults.json")
        data: dict[str, Any] = {}
        if default_path.exists():
            data.update(json.loads(default_path.read_text(encoding="utf-8")))
        user_path = path or user_data_dir() / "config.json"
        if user_path.exists():
            data.update(json.loads(user_path.read_text(encoding="utf-8")))
        allowed = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in allowed})

    def save(self, path: Path | None = None) -> None:
        target = path or user_data_dir() / "config.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({f.name: getattr(self, f.name) for f in fields(self)}, indent=2), encoding="utf-8")


def load_gestures() -> dict[str, Any]:
    path = resource_path("gestures.json")
    if not path.exists():
        return {"sets": {}}
    return json.loads(path.read_text(encoding="utf-8"))
