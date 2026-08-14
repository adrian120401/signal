from __future__ import annotations

import numpy as np

from app.domain.models import GesturePrediction
from app.classifiers.static_classifier import SklearnStaticClassifier


class SklearnDynamicClassifier(SklearnStaticClassifier):
    def predict(self, features: np.ndarray) -> GesturePrediction:
        prediction = super().predict(features)
        return GesturePrediction(prediction.label, prediction.confidence, prediction.probabilities, "dynamic-local")
