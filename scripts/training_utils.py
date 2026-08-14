from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from app.paths import artifact_dir, dataset_dir, writable_model_dir
from app.vision.feature_extractor import DynamicFeatureExtractor, StaticFeatureExtractor


@dataclass(slots=True)
class TrainingData:
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray


def _static_from_frame(frame: dict, max_hands: int = 2) -> np.ndarray:
    hands = sorted(frame.get("hands", []), key=lambda hand: 0 if str(hand.get("handedness", "")).lower().startswith("left") else 1)
    chunks = []
    for hand in hands[:max_hands]:
        coordinates = np.asarray(hand["coordinates"], dtype=np.float32).reshape(21, 3)
        side = -1.0 if str(hand.get("handedness", "")).lower().startswith("left") else 1.0
        metadata = np.array([1.0, side, float(hand.get("handedness_score", 0.0))], dtype=np.float32)
        chunks.append(np.concatenate([coordinates.reshape(-1), metadata]))
    while len(chunks) < max_hands:
        chunks.append(np.zeros(66, dtype=np.float32))
    return np.concatenate(chunks)


def _dynamic_frame(frame: dict, max_hands: int = 2) -> np.ndarray:
    base = _static_from_frame(frame, max_hands)
    hands = sorted(frame.get("hands", []), key=lambda hand: 0 if str(hand.get("handedness", "")).lower().startswith("left") else 1)
    globals_: list[float] = []
    for hand in hands[:max_hands]:
        wrist = list(hand.get("wrist", [0.0, 0.0, 0.0]))
        globals_.extend([*wrist[:3], float(hand.get("scale", 0.0)), 1.0])
    globals_.extend([0.0] * (max_hands * 5 - len(globals_)))
    return np.concatenate([base, np.asarray(globals_, dtype=np.float32)])


def _resample(sequence: np.ndarray, frames: int = 30) -> np.ndarray:
    source_x = np.linspace(0.0, 1.0, len(sequence))
    target_x = np.linspace(0.0, 1.0, frames)
    values = np.stack([np.interp(target_x, source_x, sequence[:, i]) for i in range(sequence.shape[1])], axis=1)
    velocity = np.diff(values, axis=0, prepend=values[:1])
    return np.concatenate([values.reshape(-1), velocity.reshape(-1)]).astype(np.float32)


def load_dataset(sample_type: str) -> TrainingData:
    rows: list[np.ndarray] = []
    labels: list[str] = []
    groups: list[str] = []
    for path in sorted(dataset_dir().glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample = json.loads(line)
            if sample.get("sample_type") != sample_type:
                continue
            frames = sample.get("frames") or []
            if not frames:
                continue
            if sample_type == "static":
                feature = _static_from_frame(frames[0])
            else:
                feature = _resample(np.stack([_dynamic_frame(frame) for frame in frames]))
            rows.append(feature)
            labels.append(str(sample["label"]))
            groups.append(str(sample["session_id"]))
    if not rows:
        raise ValueError(f"No hay muestras {sample_type} en {dataset_dir()}")
    return TrainingData(np.stack(rows), np.asarray(labels), np.asarray(groups))


def candidates() -> dict[str, object]:
    return {
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
        "svm_rbf": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=5.0, kernel="rbf", class_weight="balanced", random_state=42), cv=3)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=700, early_stopping=True, random_state=42)),
    }


def select_group_split(labels: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    all_labels = set(np.unique(labels).tolist())
    unique_groups = np.unique(groups)
    class_sessions = {
        label: set(groups[labels == label].tolist())
        for label in all_labels
    }
    insufficient = sorted(str(label) for label, sessions in class_sessions.items() if len(sessions) < 2)
    if insufficient:
        joined = ", ".join(insufficient)
        raise ValueError(f"Cada etiqueta necesita al menos dos sesiones. Faltan sesiones para: {joined}")

    candidates_: list[tuple[np.ndarray, np.ndarray]] = []
    for validation_group in unique_groups:
        validation_mask = groups == validation_group
        candidates_.append((np.flatnonzero(~validation_mask), np.flatnonzero(validation_mask)))

    splitter = GroupShuffleSplit(n_splits=max(128, len(unique_groups) * 24), test_size=0.25, random_state=42)
    candidates_.extend(splitter.split(np.zeros((len(labels), 1)), labels, groups=groups))

    best: tuple[tuple[float, ...], np.ndarray, np.ndarray] | None = None
    seen: set[tuple[int, ...]] = set()
    for train_idx, val_idx in candidates_:
        signature = tuple(sorted(int(index) for index in val_idx))
        if signature in seen:
            continue
        seen.add(signature)
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]
        if set(np.unique(train_labels).tolist()) != all_labels or set(np.unique(val_labels).tolist()) != all_labels:
            continue
        train_counts = [int(np.count_nonzero(train_labels == label)) for label in all_labels]
        if min(train_counts) < 3:
            continue
        val_counts = [int(np.count_nonzero(val_labels == label)) for label in all_labels]
        validation_ratio = len(val_idx) / len(labels)
        score = (float(min(val_counts)), -abs(validation_ratio - 0.25), -float(len(val_idx)))
        if best is None or score > best[0]:
            best = (score, np.asarray(train_idx), np.asarray(val_idx))

    if best is None:
        raise ValueError(
            "No existe una separación por sesiones que incluya todas las etiquetas en entrenamiento y validación. "
            "Recolectá otra sesión que contenga el vocabulario completo."
        )
    return best[1], best[2]


def train(sample_type: str) -> dict:
    data = load_dataset(sample_type)
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(data.labels)
    unique_groups = np.unique(data.groups)
    if len(unique_groups) < 2:
        raise ValueError("Se necesitan al menos dos sesiones para separar entrenamiento y validación")
    train_idx, val_idx = select_group_split(data.labels, data.groups)
    results = []
    best = None
    for name, model in candidates().items():
        started = time.perf_counter()
        model.fit(data.features[train_idx], encoded_labels[train_idx])
        fit_seconds = time.perf_counter() - started
        predictions = model.predict(data.features[val_idx])
        macro_f1 = f1_score(encoded_labels[val_idx], predictions, average="macro", zero_division=0)
        latency_start = time.perf_counter()
        for row in data.features[val_idx][: min(100, len(val_idx))]:
            model.predict_proba(row.reshape(1, -1))
        latency_ms = (time.perf_counter() - latency_start) * 1000 / min(100, len(val_idx))
        results.append({"name": name, "macro_f1": macro_f1, "latency_ms": latency_ms, "fit_seconds": fit_seconds})
        rank = (macro_f1, -latency_ms)
        if best is None or rank > best[0]:
            best = (rank, name, model, predictions)
    assert best is not None
    _, winner_name, winner, validation_predictions = best
    labels = [str(label) for label in label_encoder.classes_.tolist()]
    decoded_validation_predictions = label_encoder.inverse_transform(validation_predictions)
    winner.fit(data.features, encoded_labels)
    filename = f"{sample_type}_model.joblib"
    model_file = writable_model_dir() / filename
    joblib.dump(winner, model_file)
    feature_version = StaticFeatureExtractor.FEATURE_VERSION if sample_type == "static" else DynamicFeatureExtractor.FEATURE_VERSION
    metadata = {
        "schema_version": 1,
        "sample_type": sample_type,
        "feature_version": feature_version,
        "labels": labels,
        "selected_model": winner_name,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    model_file.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    report = {
        **metadata,
        "sample_count": len(data.labels),
        "session_count": len(unique_groups),
        "class_session_counts": {
            label: len(np.unique(data.groups[data.labels == label]))
            for label in labels
        },
        "candidates": results,
        "validation": {
            "classification_report": classification_report(data.labels[val_idx], decoded_validation_predictions, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(data.labels[val_idx], decoded_validation_predictions, labels=labels).tolist(),
            "labels": labels,
            "support_by_class": {
                label: int(np.count_nonzero(data.labels[val_idx] == label))
                for label in labels
            },
            "training_sessions": sorted(np.unique(data.groups[train_idx]).tolist()),
            "validation_sessions": sorted(np.unique(data.groups[val_idx]).tolist()),
        },
    }
    artifact = artifact_dir() / "training-report.json"
    artifact.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(np.asarray(report["validation"]["confusion_matrix"]), display_labels=labels).plot(ax=axis, cmap="Blues", colorbar=False)
    figure.tight_layout()
    figure.savefig(artifact_dir() / "confusion-matrix.png", dpi=160)
    plt.close(figure)
    return report
