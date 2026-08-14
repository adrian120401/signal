from __future__ import annotations

import numpy as np

from app.vision.feature_extractor import DynamicFeatureExtractor, StaticFeatureExtractor


def test_static_feature_has_fixed_size(synthetic_hand) -> None:
    extractor = StaticFeatureExtractor(max_hands=2)
    feature = extractor.extract([synthetic_hand])
    assert feature.shape == (extractor.feature_size,)
    assert feature.dtype == np.float32
    assert feature[63] == 1.0


def test_dynamic_feature_resamples_sequence(synthetic_hand) -> None:
    extractor = DynamicFeatureExtractor(target_frames=30)
    feature = extractor.extract([[synthetic_hand] for _ in range(12)])
    assert feature.shape == (30 * extractor.per_frame_size * 2,)
    assert np.isfinite(feature).all()
