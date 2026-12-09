"""Pemuat bundel bersama untuk MooLabel, sentimen, dan intent."""
import hashlib

import joblib
import pytest

from app.bundel import ModelUnavailable, muat_bundel

KUNCI = {"pipeline", "model_version"}


def simpan(tmp_path, isi):
    path = tmp_path / "model.joblib"
    joblib.dump(isi, path)
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def test_bundel_sah_dimuat(tmp_path):
    path, sha = simpan(tmp_path, {"pipeline": 1, "model_version": "v1"})
    assert muat_bundel(path, sha, "X_SHA256", KUNCI, "uji")["model_version"] == "v1"


def test_file_hilang(tmp_path):
    with pytest.raises(ModelUnavailable, match="tidak bisa dibaca"):
        muat_bundel(str(tmp_path / "tidak-ada.joblib"), "0" * 64, "X_SHA256", KUNCI, "uji")


def test_hash_beda_menyebut_nama_env(tmp_path):
    path, _ = simpan(tmp_path, {"pipeline": 1, "model_version": "v1"})
    with pytest.raises(ModelUnavailable, match="X_SHA256"):
        muat_bundel(path, "0" * 64, "X_SHA256", KUNCI, "uji")


@pytest.mark.parametrize("isi", [{"pipeline": 1}, ["bukan", "dict"]])
def test_isi_bukan_bundel(tmp_path, isi):
    path, sha = simpan(tmp_path, isi)
    with pytest.raises(ModelUnavailable, match="bukan bundel uji"):
        muat_bundel(path, sha, "X_SHA256", KUNCI, "uji")


def test_file_bukan_joblib(tmp_path):
    path = tmp_path / "rusak.joblib"
    path.write_bytes(b"bukan joblib")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ModelUnavailable, match="gagal dimuat"):
        muat_bundel(str(path), sha, "X_SHA256", KUNCI, "uji")
