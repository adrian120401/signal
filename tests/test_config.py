from __future__ import annotations

import json

from app.config import AppConfig, load_gestures


def test_loads_user_overrides(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"camera_index": 3, "min_prediction_confidence": 0.8, "ignored": True}), encoding="utf-8")
    config = AppConfig.load(path)
    assert config.camera_index == 3
    assert config.min_prediction_confidence == 0.8


def test_gesture_labels_are_unique() -> None:
    config = load_gestures()
    for gesture_set in config["sets"].values():
        labels = [gesture["id"] for gesture in gesture_set["gestures"]]
        assert len(labels) == len(set(labels))


def test_lsu_numbers_one_through_five_are_static() -> None:
    gestures = load_gestures()["sets"]["lsu_local"]["gestures"]
    by_id = {gesture["id"]: gesture for gesture in gestures}

    for number in range(1, 6):
        gesture = by_id[str(number)]
        assert gesture["display"] == str(number)
        assert gesture["phrase"] == str(number)
        assert gesture["type"] == "static"
