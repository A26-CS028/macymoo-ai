import functools

import numpy as np

from ..bundel import ModelUnavailable, muat_bundel
from ..config import settings
from ..moolabel.preprocess import clean
from .labels import LABELS


@functools.cache  # pengecualian tidak disimpan, jadi kegagalan dicoba lagi di request berikutnya
def load_model() -> dict:
    # bentuk bundel dari training/train_sentimen.py
    bundel = muat_bundel(
        settings.sentimen_model_path, settings.sentimen_model_sha256, "SENTIMEN_MODEL_SHA256",
        {"pipeline", "model_version", "positive_class"}, "sentimen",
    )
    if bundel.get("labels") != LABELS:
        raise ModelUnavailable("daftar label di file model tidak sama dengan LABELS")
    return bundel


def predict(texts: list[str]) -> tuple[str, list[tuple[str, float]]]:
    """(model_version, [(label, skor_positif)]). Skor = sigmoid(decision_function), sama untuk LR dan SVM."""
    bundel = load_model()
    pipe = bundel["pipeline"]
    jarak = pipe.decision_function([clean(t) for t in texts])
    # decision_function biner > 0 berarti classes_[1]; pastikan itu kelas positif
    arah = 1.0 if pipe.classes_[1] == bundel["positive_class"] else -1.0
    skor = 1 / (1 + np.exp(-arah * np.asarray(jarak, dtype=float)))
    return bundel["model_version"], [
        ("positif" if s >= 0.5 else "negatif", round(float(s), 4)) for s in skor
    ]
