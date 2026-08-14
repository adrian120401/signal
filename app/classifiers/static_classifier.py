from __future__ import annotations

from typing import Any

import numpy as np

from app.classifiers.base_classifier import StaticGestureClassifier
from app.domain.models import GesturePrediction


class SklearnStaticClassifier(StaticGestureClassifier):
    def __init__(self, model: Any, labels: list[str]) -> None:
        if not labels:
            raise ValueError("El clasificador no contiene clases")
        self.model = model
        self.labels = labels

    def predict(self, features: np.ndarray) -> GesturePrediction:
        probabilities = self.model.predict_proba(features.reshape(1, -1))[0]
        index = int(np.argmax(probabilities))
        mapping = {label: float(score) for label, score in zip(self.labels, probabilities, strict=True)}
        return GesturePrediction(self.labels[index], float(probabilities[index]), mapping, "static-local")

