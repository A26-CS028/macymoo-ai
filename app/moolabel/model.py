import functools

import numpy as np

from ..bundel import ModelUnavailable, muat_bundel
from ..config import settings
from .labels import LABELS
from .preprocess import clean


@functools.cache  # pengecualian tidak disimpan, jadi kegagalan dicoba lagi di request berikutnya
def load_model() -> dict:
    # bentuk bundel dari training/train.py
    bundel = muat_bundel(
        settings.moolabel_model_path, settings.moolabel_model_sha256, "MOOLABEL_MODEL_SHA256",
        {"pipeline", "threshold", "model_version"}, "MooLabel",
    )
    if bundel.get("labels") != LABELS:
        raise ModelUnavailable("daftar label di file model tidak sama dengan LABELS")
    return bundel


def predict(notes: list[str]) -> tuple[str, list[tuple[list[str], dict[str, float]]]]:
    bundel = load_model()
    # sama dengan training/train.py: SVM tidak punya predict_proba, pakai sigmoid
    skor = 1 / (1 + np.exp(-bundel["pipeline"].decision_function([clean(n) for n in notes])))
    ambang = bundel["threshold"]
    hasil = []
    for baris in skor:
        labels = [lab for lab, s in zip(LABELS, baris) if s > ambang]
        scores = {lab: round(float(s), 4) for lab, s in zip(LABELS, baris)}
        hasil.append((labels, scores))
    return bundel["model_version"], hasil
