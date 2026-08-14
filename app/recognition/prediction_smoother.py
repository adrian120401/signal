from __future__ import annotations

import time
from collections import Counter, deque
from collections.abc import Mapping

from app.domain.models import GesturePrediction, StablePrediction


class PredictionSmoother:
    def __init__(self, window_size: int = 12, min_confidence: float = 0.75, confirmation_frames: int = 8, cooldown_seconds: float = 1.5, source_min_confidence: Mapping[str, float] | None = None) -> None:
        self.window = deque(maxlen=window_size)
        self.min_confidence = min_confidence
        self.confirmation_frames = confirmation_frames
        self.cooldown_seconds = cooldown_seconds
        self.source_min_confidence = dict(source_min_confidence or {})
        self._candidate: str | None = None
        self._consecutive = 0
        self._stable_label: str | None = None
        self._last_confirmation: dict[str, float] = {}
        self._armed_labels: set[str] = set()

    def reset(self) -> None:
        if self._stable_label:
            self._armed_labels.add(self._stable_label)
        self.window.clear()
        self._candidate = None
        self._consecutive = 0
        self._stable_label = None

    def update(self, prediction: GesturePrediction | None, hands_present: bool, now: float | None = None) -> StablePrediction | None:
        now = time.monotonic() if now is None else now
        if not hands_present:
            self.reset()
            return None
        threshold = self.min_confidence if prediction is None else self.source_min_confidence.get(prediction.source, self.min_confidence)
        if prediction is None or prediction.confidence < threshold:
            self.window.append(None)
            self._candidate = None
            self._consecutive = 0
            if self._stable_label:
                self._armed_labels.add(self._stable_label)
            self._stable_label = None
            return None

        self.window.append(prediction)
        if prediction.label == self._candidate:
            self._consecutive += 1
        else:
            if self._stable_label and prediction.label != self._stable_label:
                self._armed_labels.add(self._stable_label)
            self._candidate = prediction.label
            self._consecutive = 1

        if self._consecutive < self.confirmation_frames:
            return None

        matching = [item.confidence for item in self.window if item is not None and item.label == prediction.label]
        labels = [item.label for item in self.window if item is not None]
        if not matching or Counter(labels).most_common(1)[0][0] != prediction.label:
            return None
        confidence = sum(matching) / len(matching)
        if confidence < threshold:
            return None

        last = self._last_confirmation.get(prediction.label, float("-inf"))
        transitioned = self._stable_label != prediction.label
        first_ever = prediction.label not in self._last_confirmation
        released = prediction.label in self._armed_labels
        cooldown_passed = now - last >= self.cooldown_seconds
        newly_confirmed = transitioned and cooldown_passed and (first_ever or released)
        self._stable_label = prediction.label
        if newly_confirmed:
            self._last_confirmation[prediction.label] = now
            self._armed_labels.discard(prediction.label)
        return StablePrediction(prediction.label, confidence, now, newly_confirmed)
