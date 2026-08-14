from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.domain.models import GesturePrediction


class StaticGestureClassifier(ABC):
    @abstractmethod
    def predict(self, features: np.ndarray) -> GesturePrediction | None: ...


class DynamicGestureClassifier(ABC):
    @abstractmethod
    def predict(self, features: np.ndarray) -> GesturePrediction | None: ...

