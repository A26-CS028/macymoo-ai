import functools
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np

from ..config import settings
from ..moolabel.preprocess import clean
from .labels import LABELS

ROOT = Path(__file__).resolve().parents[2]


class ModelUnavailable(Exception):
    """File model sentimen hilang, berubah, atau bukan bundel dari training/train_sentimen.py."""


@functools.cache  # pengecualian tidak disimpan, jadi kegagalan dicoba lagi di request berikutnya
def load_model() -> dict:
    path = Path(settings.sentimen_model_path)
    if not path.is_absolute():
        path = ROOT / path
    try:
        isi = path.read_bytes()
    except OSError as e:
        raise ModelUnavailable(f"file model tidak bisa dibaca: {path.name}") from e
    if hashlib.sha256(isi).hexdigest() != settings.sentimen_model_sha256:
        raise ModelUnavailable(f"sha256 {path.name} tidak sama dengan SENTIMEN_MODEL_SHA256")
    try:
        bundel = joblib.load(io.BytesIO(isi))  # dari bytes yang sama dengan yang dicek hash-nya
    except Exception as e:
        raise ModelUnavailable(f"file model gagal dimuat: {type(e).__name__}") from e
    if not isinstance(bundel, dict) or not {"pipeline", "model_version", "positive_class"} <= bundel.keys():
        raise ModelUnavailable("isi file model bukan bundel sentimen")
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
