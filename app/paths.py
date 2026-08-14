from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


APP_NAME = "SignsRecognition"


def bundled_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


def resource_path(*parts: str) -> Path:
    return bundled_root().joinpath("app", "resources", *parts)


def model_path(*parts: str) -> Path:
    return bundled_root().joinpath("models", *parts)


def user_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = base / APP_NAME
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        fallback = Path(tempfile.gettempdir()) / APP_NAME
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def writable_model_dir() -> Path:
    path = (user_data_dir() / "models") if getattr(sys, "frozen", False) else bundled_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir() -> Path:
    override = os.environ.get("SIGNS_DATASET_DIR")
    default = user_data_dir() / "datasets" if getattr(sys, "frozen", False) else bundled_root() / "datasets"
    path = Path(override) if override else default
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_dir() -> Path:
    override = os.environ.get("SIGNS_ARTIFACT_DIR")
    default = user_data_dir() / "artifacts" if getattr(sys, "frozen", False) else bundled_root() / "artifacts"
    path = Path(override) if override else default
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_model(filename: str) -> Path:
    writable = writable_model_dir() / filename
    return writable if writable.exists() else model_path(filename)
