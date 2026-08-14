from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib

from app.classifiers.dynamic_classifier import SklearnDynamicClassifier
from app.classifiers.static_classifier import SklearnStaticClassifier

logger = logging.getLogger(__name__)


def load_classifier(path: Path, expected_feature_version: str, dynamic: bool = False) -> Any | None:
    if not path.exists():
        return None
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        raise ValueError(f"Falta metadata para el modelo {path.name}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("feature_version") != expected_feature_version:
        raise ValueError("El modelo fue creado con una versión incompatible de características")
    payload = joblib.load(path)
    labels = list(metadata.get("labels", []))
    klass = SklearnDynamicClassifier if dynamic else SklearnStaticClassifier
    return klass(payload, labels)

