from __future__ import annotations

import json

import numpy as np

from scripts import training_utils


def test_group_split_covers_every_label_on_both_sides() -> None:
    labels = np.asarray(["hola"] * 6 + ["gracias"] * 6 + ["hola", "gracias"] * 4)
    groups = np.asarray(["hola-only"] * 6 + ["gracias-only"] * 6 + ["complete"] * 8)

    train_idx, val_idx = training_utils.select_group_split(labels, groups)

    assert set(labels[train_idx]) == {"hola", "gracias"}
    assert set(labels[val_idx]) == {"hola", "gracias"}
    assert set(groups[val_idx]) == {"complete"}


def test_group_split_explains_when_a_label_has_only_one_session() -> None:
    labels = np.asarray(["hola"] * 4 + ["gracias"] * 4)
    groups = np.asarray(["session-a"] * 4 + ["session-b"] * 4)

    with np.testing.assert_raises_regex(ValueError, "al menos dos sesiones"):
        training_utils.select_group_split(labels, groups)


def test_static_training_writes_model_and_report(tmp_path, monkeypatch) -> None:
    datasets = tmp_path / "datasets"
    models = tmp_path / "models"
    artifacts = tmp_path / "artifacts"
    datasets.mkdir()
    models.mkdir()
    artifacts.mkdir()
    monkeypatch.setattr(training_utils, "dataset_dir", lambda: datasets)
    monkeypatch.setattr(training_utils, "writable_model_dir", lambda: models)
    monkeypatch.setattr(training_utils, "artifact_dir", lambda: artifacts)

    for session in range(3):
        path = datasets / f"session-{session}.jsonl"
        lines = []
        for label_index, label in enumerate(("1", "2")):
            for sample_index in range(8):
                coordinates = np.zeros((21, 3), dtype=float)
                coordinates[:, 0] = label_index * 2.0 + sample_index * 0.001
                sample = {
                    "schema_version": 1,
                    "sample_id": f"{session}-{label}-{sample_index}",
                    "session_id": f"session-{session}",
                    "label": label,
                    "sample_type": "static",
                    "frames": [{"hands": [{
                        "handedness": "Right",
                        "handedness_score": 0.99,
                        "coordinates": coordinates.tolist(),
                        "wrist": [0.5, 0.5, 0.0],
                        "scale": 0.2,
                    }]}],
                }
                lines.append(json.dumps(sample))
        path.write_text("\n".join(lines), encoding="utf-8")

    report = training_utils.train("static")
    assert report["sample_count"] == 48
    assert report["session_count"] == 3
    assert report["labels"] == ["1", "2"]
    assert report["validation"]["support_by_class"] == {"1": 8, "2": 8}
    assert (models / "static_model.joblib").exists()
    assert (models / "static_model.json").exists()
    assert (artifacts / "training-report.json").exists()
    assert (artifacts / "confusion-matrix.png").exists()
