from __future__ import annotations

from app.domain.models import GesturePrediction
from app.recognition.prediction_smoother import PredictionSmoother


def prediction(label="hola", confidence=0.9):
    return GesturePrediction(label, confidence)


def test_requires_consecutive_predictions() -> None:
    smoother = PredictionSmoother(window_size=5, confirmation_frames=3, min_confidence=0.75)
    assert smoother.update(prediction(), True, now=0.0) is None
    assert smoother.update(prediction(), True, now=0.1) is None
    stable = smoother.update(prediction(), True, now=0.2)
    assert stable and stable.newly_confirmed


def test_low_confidence_stays_analyzing() -> None:
    smoother = PredictionSmoother(5, 0.75, 2, 1.5)
    assert smoother.update(prediction(confidence=0.4), True, now=0.0) is None


def test_held_pose_is_not_reconfirmed_after_cooldown() -> None:
    smoother = PredictionSmoother(5, 0.75, 2, 1.5)
    smoother.update(prediction(), True, now=0.0)
    first = smoother.update(prediction(), True, now=0.1)
    assert first and first.newly_confirmed
    held = smoother.update(prediction(), True, now=4.0)
    assert held and not held.newly_confirmed


def test_release_rearms_same_label() -> None:
    smoother = PredictionSmoother(5, 0.75, 2, 1.5)
    smoother.update(prediction(), True, now=0.0)
    smoother.update(prediction(), True, now=0.1)
    smoother.update(None, False, now=0.2)
    smoother.update(prediction(), True, now=2.0)
    stable = smoother.update(prediction(), True, now=2.1)
    assert stable and stable.newly_confirmed


def test_dynamic_predictions_can_use_a_source_specific_threshold() -> None:
    smoother = PredictionSmoother(
        5,
        min_confidence=0.75,
        confirmation_frames=2,
        source_min_confidence={"dynamic-local": 0.45},
    )
    dynamic = GesturePrediction("hola", 0.47, source="dynamic-local")

    assert smoother.update(dynamic, True, now=0.0) is None
    stable = smoother.update(dynamic, True, now=0.1)

    assert stable and stable.label == "hola" and stable.newly_confirmed
