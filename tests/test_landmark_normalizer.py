from __future__ import annotations

import numpy as np

from app.domain.models import DetectedHand
from app.vision.landmark_normalizer import LandmarkNormalizer


def test_wrist_is_origin_and_values_are_finite(synthetic_hand) -> None:
    normalized = LandmarkNormalizer().normalize(synthetic_hand)
    np.testing.assert_allclose(normalized.shape[0], np.zeros(3), atol=1e-6)
    assert np.isfinite(normalized.shape).all()
    assert normalized.scale > 0


def test_translation_and_scale_do_not_change_shape(synthetic_hand) -> None:
    normalizer = LandmarkNormalizer()
    first = normalizer.normalize(synthetic_hand).shape
    transformed = synthetic_hand.landmarks * 2.7 + np.array([0.2, -0.3, 0.1], dtype=np.float32)
    second_hand = DetectedHand(transformed, transformed.copy(), "Right", 0.99)
    second = normalizer.normalize(second_hand).shape
    np.testing.assert_allclose(first, second, atol=2e-5)


def test_zero_scale_is_rejected() -> None:
    hand = DetectedHand(np.zeros((21, 3)), np.zeros((21, 3)), "Right", 1.0)
    try:
        LandmarkNormalizer().normalize(hand)
    except ValueError as exc:
        assert "escala" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
