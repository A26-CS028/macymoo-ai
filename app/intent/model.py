import functools

from ..bundel import ModelUnavailable, muat_bundel
from ..config import settings
from ..moolabel.preprocess import clean
from .labels import LABELS
from .skor import skor_intent


@functools.cache  # pengecualian tidak disimpan, jadi kegagalan dicoba lagi di request berikutnya
def load_model() -> dict:
    # bentuk bundel dari training/train_intent.py
    bundel = muat_bundel(
        settings.intent_model_path, settings.intent_model_sha256, "INTENT_MODEL_SHA256",
        {"pipeline", "model_version"}, "intent",
    )
    if bundel.get("labels") != LABELS or list(bundel["pipeline"].classes_) != LABELS:
        raise ModelUnavailable("daftar label di file model tidak sama dengan LABELS")
    return bundel


def klasifikasi(message: str) -> tuple[str, float]:
    """(intent, keyakinan 0-1) untuk satu pesan."""
    bundel = load_model()
    proba = skor_intent(bundel["pipeline"].decision_function([clean(message)]))[0]
    i = int(proba.argmax())
    return LABELS[i], round(float(proba[i]), 4)
