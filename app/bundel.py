import hashlib
import io
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]


class ModelUnavailable(Exception):
    """File model hilang, berubah, atau bukan bundel yang diharapkan."""


def muat_bundel(path: str, sha256: str, nama_env: str, kunci: set[str], jenis: str) -> dict:
    """Baca file joblib dan cek sha256 serta kunci bundelnya; daftar label dicek pemanggil."""
    file = Path(path)
    if not file.is_absolute():
        file = ROOT / file
    try:
        isi = file.read_bytes()
    except OSError as e:
        raise ModelUnavailable(f"file model tidak bisa dibaca: {file.name}") from e
    if hashlib.sha256(isi).hexdigest() != sha256:
        raise ModelUnavailable(f"sha256 {file.name} tidak sama dengan {nama_env}")
    try:
        # dimuat dari bytes yang sama dengan yang dicek hash-nya
        bundel = joblib.load(io.BytesIO(isi))
    except Exception as e:
        raise ModelUnavailable(f"file model gagal dimuat: {type(e).__name__}") from e
    # isi lain ditolak agar tidak berakhir 500
    if not isinstance(bundel, dict) or not kunci <= bundel.keys():
        raise ModelUnavailable(f"isi file model bukan bundel {jenis}")
    return bundel
