import functools
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np

from ..config import settings
from ..moolabel.preprocess import clean
from .labels import LABELS
from .skor import skor_intent

ROOT = Path(__file__).resolve().parents[2]


class ModelUnavailable(Exception):
    """File model intent hilang, berubah, atau bukan bundel dari training/train_intent.py."""


@functools.cache  # pengecualian tidak disimpan, jadi kegagalan dicoba lagi di request berikutnya
def load_model() -> dict:
    path = Path(settings.intent_model_path)
    if not path.is_absolute():
        path = ROOT / path
    try:
        isi = path.read_bytes()
    except OSError as e:
        raise ModelUnavailable(f"file model tidak bisa dibaca: {path.name}") from e
    if hashlib.sha256(isi).hexdigest() != settings.intent_model_sha256:
        raise ModelUnavailable(f"sha256 {path.name} tidak sama dengan INTENT_MODEL_SHA256")
    try:
        bundel = joblib.load(io.BytesIO(isi))  # dari bytes yang sama dengan yang dicek hash-nya
    except Exception as e:
        raise ModelUnavailable(f"file model gagal dimuat: {type(e).__name__}") from e
    if not isinstance(bundel, dict) or not {"pipeline", "model_version"} <= bundel.keys():
        raise ModelUnavailable("isi file model bukan bundel intent")
    if bundel.get("labels") != LABELS or list(bundel["pipeline"].classes_) != LABELS:
        raise ModelUnavailable("daftar label di file model tidak sama dengan LABELS")
    return bundel


def klasifikasi(message: str) -> tuple[str, float]:
    """(intent, keyakinan 0-1) untuk satu pesan."""
    bundel = load_model()
    proba = skor_intent(bundel["pipeline"].decision_function([clean(message)]))[0]
    i = int(proba.argmax())
    return LABELS[i], round(float(proba[i]), 4)
